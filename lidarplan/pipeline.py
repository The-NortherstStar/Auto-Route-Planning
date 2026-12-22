"""Runs the whole plan: terrain -> steps 1–7 -> sorties, and packs results for the page."""
import base64
import io
import math
import time

import numpy as np
from shapely.geometry import Polygon

from .params import Params
from .terrain import fetch_gedtm30, build_terrain, lonlat_box
from .profile import design_speed, close_ceiling, joints_of
from .lines import guide_function, choose_lines, pair_overlap
from .density import cell_grid, compute_density, repair_speeds, reprofile_slowed, restore_overlaps
from .turns import order_and_turns
from .missions import split, lower_bound, describe_cut, path_lines
from .transit import build_sorties, rdp


class Plan:
    pass


def get_terrain(poly_ll, home_ll, p, dtm_path=None, log=print, extra_pts=(), epsg=None):
    pts = list(poly_ll) + ([home_ll] if home_ll else []) + list(extra_pts)
    box = lonlat_box(pts)
    if dtm_path is None:
        dtm_path = fetch_gedtm30(*lonlat_box(pts, 0.014), log=log)
    T = build_terrain(dtm_path, *box, res=p.grid, margin=900.0, log=log, epsg=epsg)
    T.path = dtm_path
    return T


def run(poly_ll, home_ll, params=None, dtm_path=None, log=print, progress=None, terrain=None):
    t_start = time.time()
    p = params or Params()
    prog = progress or (lambda s: None)
    P = Plan()
    P.p = p
    P.log = []

    def L(msg):
        P.log.append(msg)
        log(msg)

    prog("Terrain")
    T = terrain or get_terrain(poly_ll, home_ll, p, dtm_path, log=L)
    P.T = T
    poly = Polygon([T.to_xy(*q) for q in poly_ll])
    if not poly.is_valid:
        poly = poly.buffer(0)
    P.poly = poly
    if home_ll:
        home = T.to_xy(*home_ll)
    else:
        c = poly.centroid
        home = (c.x, c.y)
        L("No home point given: using the polygon centre")
    P.home = home
    flags = []

    # step 1
    prog("Step 1: speed from density")
    S1 = design_speed(p)
    P.s1 = S1
    L(f"Step 1: v* = {S1['vstar']:.2f} m/s, design speed {S1['v']:.1f} m/s, ramps +{S1['gup']:.3f} / -{S1['gdn']:.3f}, edge range {S1['edge_range']:.0f} m")
    if not S1["feasible"]:
        raise ValueError(f"Density target infeasible: v* = {S1['vstar']:.2f} < vmin. Levers: {S1['levers']}.")
    if not S1["range_ok"]:
        flags.append(dict(rule="range", text=f"edge slant range {S1['edge_range']:.0f} m exceeds {p.rmax:.0f} m"))

    # steps 2–3
    prog("Steps 2–3: line field and guide surface")
    G = guide_function(T, poly, p, log=L)
    if G["a1_warn"]:
        flags.append(dict(rule="A1", text="contour direction turns by more than 90° inside the polygon (summit or bowl); consider splitting it"))
    prog("Step 3: choosing lines")
    lines, gaps, f3 = choose_lines(T, G, poly, p, S1["v"], log=L, progress=prog)
    flags += f3
    L(f"Step 3: {len(lines)} lines, {sum(l.length for l in lines)/1000:.1f} km")

    # step 4 (final, refined profiles)
    prog("Step 4: profiles")
    from .profile import solve_line
    for k, ln in enumerate(lines):
        pr = solve_line(ln.g, p, S1["v"], refine=True)
        if pr is not None:
            ln.prof = pr

    # step 5
    prog("Step 5: density")
    X, Y, ins = cell_grid(poly, p.dens_cell)
    cells = np.column_stack([X[ins], Y[ins], T.h(X[ins], Y[ins])])
    speeds = [ln.prof["v"] for ln in lines]
    rho0, contrib = compute_density(T, lines, cells, speeds, p)
    share0 = float((rho0 >= p.rho).mean())
    line_time0 = sum(ln.length / ln.prof["v"] for ln in lines)
    new_v = repair_speeds(lines, contrib, len(cells), p, log=L)
    slack = reprofile_slowed(T, lines, new_v, p, log=L)
    restore_overlaps(T, lines, slack, p, log=L)
    speeds = [ln.prof["v"] for ln in lines]
    rho, contrib = compute_density(T, lines, cells, speeds, p)
    share = float((rho >= p.rho).mean())
    line_time = sum(ln.length / ln.prof["v"] for ln in lines)
    L(f"Step 5: density target met on {share0*100:.1f}% of cells before, {share*100:.1f}% after; line time {line_time0:.0f} s -> {line_time:.0f} s")
    if share < 1:
        flags.append(dict(rule="density", text=f"{(1-share)*100:.1f}% of cells stay below {p.rho:.0f} pts/m² (usually slopes facing away from every line)"))
    P.density = dict(cells=cells, rho=rho, X=X, Y=Y, ins=ins, share0=share0, share=share,
                     line_time0=line_time0, line_time=line_time)

    # step 6
    prog("Step 6: directions and turns")
    path = order_and_turns(T, lines, p, log=L)
    P.path = path
    lt = sum(e["t1"] - e["t0"] for e in path if e["kind"] == "line")
    tt = sum(e["time"] for e in path if e["kind"] == "turn")
    L(f"Step 6: {lt:.1f} s of lines + {tt:.1f} s of turns = {(lt+tt)/60:.1f} min")

    # step 7
    prog("Step 7: missions")
    res = split(path, p)
    if res is None:
        raise ValueError("No valid mission split: K may be too short for the shortest allowed strip.")
    presets = {}
    for name, kw in (("quality first", dict(lamM=0.1)), ("fewest missions", dict(lamM=10.0)), ("whole lines only", dict(lref=900.0))):
        r = split(path, p, **kw)
        presets[name] = None if r is None else dict(count=r["count"], penalty=round(r["penalty"], 3))
    lb = lower_bound(path, p)
    L(f"Step 7: {res['count']} missions, penalty {res['penalty']:.3f}, lower bound {lb}")
    P.split, P.presets, P.lower_bound = res, presets, lb

    # sorties
    prog("Sorties: home and transit")
    sorties = build_sorties(T, home, path, res, p)
    for s in sorties:
        flags += s["flags"]
        s["waypoints"] = sortie_waypoints(T, s, path, p)
    P.sorties = sorties
    # line flags
    for k, ln in enumerate(lines):
        for f in ln.prof.get("flags", []):
            ff = dict(f)
            ff["line"] = k + 1
            flags.append(ff)
        if ln.prof.get("rule") == "R2":
            flags.append(dict(rule="R2", line=k + 1, text=f"line {k+1} slowed to {ln.prof['v']:.1f} m/s for steep ground"))
    P.lines, P.gaps, P.G, P.flags = lines, gaps, G, flags
    P.overlaps = []
    for k in range(len(lines) - 1):
        s, o, _ = pair_overlap(T, lines[k], lines[k + 1], p)
        P.overlaps.append(dict(a=k + 1, b=k + 2, s=s.tolist(), o=[None if not np.isfinite(x) else round(float(x), 3) for x in o],
                               min=round(float(np.nanmin(o)), 3) if np.isfinite(o).any() else None))
    P.runtime = time.time() - t_start
    L(f"Done in {P.runtime:.0f} s")
    prog("Done")
    return P


SORTIE_PARAMS = ("transit_speed", "transit_clear", "takeoff_climb", "endurance_min", "reserve", "imu_run")


def rehome(P, home_ll, sortie_params=None, dtm_path=None, log=print):
    """Move home (and optionally change the sortie settings) and rebuild only the sorties:
    take-off, transits, IMU runs, landing and the endurance check. Lines, profiles, density,
    directions and the mission split are kept as they are."""
    t0 = time.time()
    p = P.p
    for k, v in (sortie_params or {}).items():
        if k in SORTIE_PARAMS and v is not None:
            setattr(p, k, float(v))
    T = P.T
    hx, hy = T.to_xy(*home_ll)
    if not T.inside(np.array(hx), np.array(hy), margin=200.0):
        # the new home is off the terrain grid: rebuild the grid (same UTM zone) to cover it too
        log("New home is outside the terrain grid: extending the terrain")
        ring = [list(T.to_lonlat(x, y)) for x, y in P.poly.exterior.coords]
        old_home = list(T.to_lonlat(*P.home))
        P.T = T = get_terrain(ring, home_ll, p, dtm_path=dtm_path, log=log, extra_pts=[old_home], epsg=T.epsg)
    P.home = (hx, hy)
    sorties = build_sorties(T, P.home, P.path, P.split, p)
    for s in sorties:
        s["waypoints"] = sortie_waypoints(T, s, P.path, p)
    P.sorties = sorties
    P.flags = [f for f in P.flags if f.get("rule") not in ("endurance", "climb")] + [f for s in sorties for f in s["flags"]]
    msg = (f"Home moved to {home_ll[1]:.5f}, {home_ll[0]:.5f}: {len(sorties)} sorties rebuilt in {time.time()-t0:.1f} s, "
           f"longest {max(s['times']['total'] for s in sorties)/60:.1f} min of {sorties[0]['times']['budget']/60:.1f} min budget")
    P.log.append(msg)
    log(msg)
    return P


def sortie_waypoints(T, s, path, p):
    """Waypoints for one sortie (local xy, altitude AMSL)."""
    L = path_lines(path)
    hx, hy = s["home"]
    wps = [dict(x=hx, y=hy, z=s["z_home"], type="takeoff"), dict(x=hx, y=hy, z=s["z_takeoff"], type="takeoff top")]
    for q in s["out"]["pts"][1:]:
        wps.append(dict(x=q[0], y=q[1], z=q[2], type="transit"))
    wps[-1]["type"] = "imu run start"
    for seg in s["segs"]:
        if seg["kind"] == "scan":
            e = L[seg["line"]]
            i0, i1 = seg["i0"], seg["i1"]
            idx = set([i0, i1])
            for j in joints_of(e["kinds"]):
                if i0 < j < i1:
                    idx.add(j)
            for j in rdp(e["xy"][i0:i1 + 1], 1.0):
                idx.add(i0 + int(j))
            for j in sorted(idx):
                kind = e["kinds"][min(j, len(e["kinds"]) - 1)]
                wps.append(dict(x=float(e["xy"][j, 0]), y=float(e["xy"][j, 1]), z=float(e["z"][j]), type="scan",
                                line=seg["line"] + 1, speed=e["v"], piece={"F": "level", "C": "climb", "D": "descent"}[kind],
                                s=float(e["s"][j])))
        else:
            tr = s["turns"][seg["after"]]
            pts = np.column_stack([tr["xy"], tr["z"]])
            for j in rdp(pts, 1.0)[1:-1]:
                wps.append(dict(x=float(pts[j, 0]), y=float(pts[j, 1]), z=float(pts[j, 2]), type="turn"))
    bx, by = s["imu_b"]
    wps.append(dict(x=bx, y=by, z=s["z1"], type="imu run end"))
    for q in s["back"]["pts"][1:]:
        wps.append(dict(x=q[0], y=q[1], z=q[2], type="transit"))
    wps.append(dict(x=hx, y=hy, z=s["z_home"], type="landing"))
    ded = [wps[0]]
    for w in wps[1:]:
        q = ded[-1]
        if abs(w["x"] - q["x"]) < 0.05 and abs(w["y"] - q["y"]) < 0.05 and abs(w["z"] - q["z"]) < 0.05:
            continue
        ded.append(w)
    wps = ded
    for w in wps:
        w["agl"] = float(w["z"] - T.h(np.array(w["x"]), np.array(w["y"])))
    return wps


# ------------------------------------------------------------------ for the page
def hillshade(z, res):
    gy, gx = np.gradient(z, res)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az, alt = math.radians(315), math.radians(45)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    return np.clip(hs, 0, 1)


def png_b64(rgba):
    from PIL import Image
    im = Image.fromarray((np.clip(rgba, 0, 1) * 255).astype("uint8"))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def grid_bounds_ll(T, x0, y0, x1, y1):
    lo = T.to_lonlat(x0, y0)
    hi = T.to_lonlat(x1, y1)
    return [[lo[1], lo[0]], [hi[1], hi[0]]]


def terrain_overlay(T):
    hs = hillshade(T.z, T.res)[::-1]
    z = T.z[::-1]
    zn = (z - z.min()) / max(1e-9, z.max() - z.min())
    import matplotlib.cm as cm
    col = cm.terrain(0.15 + 0.7 * zn)
    col[..., :3] *= (0.55 + 0.45 * hs[..., None])
    col[..., 3] = 0.65
    x0, y0, x1, y1 = T.extent
    return dict(png=png_b64(col), bounds=grid_bounds_ll(T, x0, y0, x1, y1), zmin=float(T.z.min()), zmax=float(T.z.max()),
                res=T.res, source=T.source)


def ll(T, xy):
    lon, lat = T.to_lonlat(np.asarray(xy)[:, 0], np.asarray(xy)[:, 1])
    return [[float(a), float(b)] for a, b in zip(lon, lat)]


def to_page(P):
    T, p = P.T, P.p
    feats = [dict(type="Feature", geometry=dict(type="Polygon", coordinates=[ll(T, np.array(P.poly.exterior.coords))]),
                  properties=dict(kind="polygon"))]
    for k, ln in enumerate(P.lines):
        feats.append(dict(type="Feature", geometry=dict(type="LineString", coordinates=ll(T, ln.xy)),
                          properties=dict(kind="line", line=k + 1, v=ln.prof["v"], rule=ln.prof["rule"], links=ln.prof["links"])))
    for e in P.path:
        if e["kind"] == "turn":
            feats.append(dict(type="Feature", geometry=dict(type="LineString", coordinates=ll(T, e["xy"])),
                              properties=dict(kind="turn", after=e["after"] + 1, time=round(e["time"], 1))))
    for s in P.sorties:
        for nm in ("out", "back"):
            feats.append(dict(type="Feature", geometry=dict(type="LineString", coordinates=ll(T, s[nm]["pts"][:, :2])),
                              properties=dict(kind="transit", sortie=s["index"])))
        wp = np.array([[w["x"], w["y"]] for w in s["waypoints"] if w["type"] in ("scan", "turn")])
        if len(wp) > 1:
            feats.append(dict(type="Feature", geometry=dict(type="LineString", coordinates=ll(T, wp)),
                              properties=dict(kind="mission", sortie=s["index"])))
    hl = T.to_lonlat(*P.home)
    feats.append(dict(type="Feature", geometry=dict(type="Point", coordinates=[hl[0], hl[1]]), properties=dict(kind="home")))
    # profiles
    profs = []
    for k, ln in enumerate(P.lines):
        st = max(1, len(ln.g) // 600)
        U = close_ceiling(ln.g + p.hhi, p)
        profs.append(dict(line=k + 1, s=ln.s[::st].round(1).tolist(), g=ln.g[::st].round(1).tolist(),
                          lo=(ln.g + p.hlo)[::st].round(1).tolist(), hi=(ln.g + p.hhi)[::st].round(1).tolist(),
                          hic=U[::st].round(1).tolist(), z=ln.z[::st].round(1).tolist(), v=ln.prof["v"],
                          links=ln.prof["links"], rule=ln.prof["rule"], sf=None if not math.isfinite(ln.prof.get("shortest_flat", math.inf)) else round(ln.prof["shortest_flat"]),
                          agl=[round(ln.prof["agl_min"]), round(ln.prof["agl_max"])]))
    # density overlay
    D = P.density
    R = np.full(D["X"].shape, np.nan)
    R[D["ins"]] = D["rho"]
    # same scale as the 3-D view: below target red (far below) to orange (just below);
    # at target light blue, darkening to deep blue at 2x target and above
    r = np.nan_to_num(R / p.rho)
    lo = np.array([198, 20, 20]) / 255, np.array([255, 170, 0]) / 255
    hi = np.array([120, 190, 255]) / 255, np.array([21, 60, 160]) / 255
    f_lo = np.clip(r, 0, 1)[..., None]
    f_hi = np.clip(r - 1, 0, 1)[..., None]
    rgb = np.where((r < 1)[..., None], lo[0] + (lo[1] - lo[0]) * f_lo, hi[0] + (hi[1] - hi[0]) * f_hi)
    col = np.concatenate([rgb, np.where(np.isfinite(R), np.where(r < 1, 0.9, 0.7), 0)[..., None]], -1)
    # rows of the cell grid run south to north; image rows run north to south
    col = col[::-1]
    hc = p.dens_cell / 2
    x0, y0 = D["X"][0, 0] - hc, D["Y"][0, 0] - hc
    x1, y1 = D["X"][-1, -1] + hc, D["Y"][-1, -1] + hc
    hist, edges = np.histogram(D["rho"], bins=40, range=(0, max(3 * p.rho, float(np.percentile(D["rho"], 99)))))
    L_ = path_lines(P.path)
    timeline = [dict(kind=e["kind"], t0=round(e["t0"], 1), t1=round(e["t1"], 1),
                     label=(f"ℓ{e['line']+1}" if e["kind"] == "line" else "")) for e in P.path]
    missions = []
    for s in P.sorties:
        m = s["mission"]
        missions.append(dict(index=s["index"], start=describe_cut(m["start_cut"], L_), end=describe_cut(m["end_cut"], L_, end=True),
                             t0=round(m["t0"], 1), t1=round(m["t1"], 1), scan=round(m["time"], 1), penalty=round(m["penalty"], 3),
                             times={k: round(v, 1) for k, v in s["times"].items()}, waypoints=len(s["waypoints"]),
                             ok=s["times"]["total"] <= s["times"]["budget"]))
    summary = dict(
        area_km2=round(P.poly.area / 1e6, 3), v=P.s1["v"], vstar=round(P.s1["vstar"], 2), gup=round(P.s1["gup"], 3),
        gdn=round(P.s1["gdn"], 3), s0=round(P.s1["s0"], 1), edge_range=round(P.s1["edge_range"]),
        lines=len(P.lines), km=round(sum(l.length for l in P.lines) / 1000, 2), links=sum(l.prof["links"] for l in P.lines),
        density_before=round(P.density["share0"] * 100, 1), density_after=round(P.density["share"] * 100, 1),
        rho_min=round(float(P.density["rho"].min())), rho_median=round(float(np.median(P.density["rho"]))),
        line_time=round(sum(e["t1"] - e["t0"] for e in P.path if e["kind"] == "line"), 1),
        turn_time=round(sum(e["time"] for e in P.path if e["kind"] == "turn"), 1),
        missions=P.split["count"], penalty=round(P.split["penalty"], 3), lower_bound=P.lower_bound, presets=P.presets,
        runtime=round(P.runtime), heading=round(P.G["heading_global"], 1), terrain=T.source, grid=T.res)
    return dict(geojson=dict(type="FeatureCollection", features=feats), profiles=profs, overlaps=P.overlaps,
                density=dict(png=png_b64(col), bounds=grid_bounds_ll(T, x0, y0, x1, y1), hist=hist.tolist(),
                             edges=edges.round(1).tolist(), target=p.rho),
                timeline=timeline, missions=missions, gaps=P.gaps, flags=P.flags, summary=summary, log=P.log)
