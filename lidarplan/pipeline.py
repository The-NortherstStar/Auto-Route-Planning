"""Runs the whole plan: terrain -> steps 1–7 -> sorties."""
import time
from types import SimpleNamespace

import numpy as np
from shapely import contains_xy, transform as shapely_transform
from shapely.geometry import Polygon

from .params import Params
from .terrain import build_terrain
from .profile import design_speed, joints_of, solve_line
from .progress import cancel_scope, check
from .lines import grid_xy, guide_function, choose_lines, pair_overlap
from .density import cell_grid, compute_density, repair_speeds, reprofile_slowed, restore_overlaps
from .turns import order_and_turns
from .missions import split, lower_bound, path_lines
from .transit import build_sorties, rdp

MAX_MISSING = 0.02      # largest share of the polygon that may lack DTM data


class Plan:
    pass


def run(polygon, dtm_path=None, params=None, home=None, log=print, progress=None, terrain=None,
        cancelled=None):
    """Plan a survey of `polygon` (shapely Polygon, or [(x, y)]) over the DTM file. The polygon
    and `home` (x, y) are in the DTM's own CRS. Without a home point no take-off, transit or
    landing is planned (P.sorties is empty). progress(fraction, text) reports the steps;
    planning stops with progress.Cancelled soon after cancelled() turns true."""
    with cancel_scope(cancelled):
        return _run(polygon, dtm_path, params, home, log, progress, terrain)


def _run(polygon, dtm_path, params, home_src, log, progress, terrain):
    t_start = time.time()
    p = params or Params()

    def prog(frac, text):
        check()
        if progress:
            progress(frac, text)
    P = Plan()
    P.p = p
    P.log = []

    def L(msg):
        P.log.append(msg)
        log(msg)

    prog(0.0, "Terrain")
    if not hasattr(polygon, "exterior"):
        polygon = Polygon(polygon)
    pts = list(polygon.exterior.coords) + ([home_src] if home_src else [])
    T = terrain or build_terrain(dtm_path, pts, res=p.grid, log=L)
    P.T = T
    poly = shapely_transform(polygon, lambda c: np.column_stack(T.from_src(c[:, 0], c[:, 1])))
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.geom_type != "Polygon":
        raise ValueError("The polygon crosses itself; draw it again.")
    P.poly = poly
    P.home = tuple(float(c) for c in T.from_src(*home_src)) if home_src else None
    flags = []
    X, Y = grid_xy(T)
    inside = contains_xy(poly, X, Y)
    if not inside.any():
        raise ValueError("The polygon is too small to plan.")
    miss = float(T.missing[inside].mean())
    if miss > MAX_MISSING:
        raise ValueError(f"The DTM has no data in {miss*100:.0f}% of the polygon, so heights above "
                         "ground there would be guesses. Use a DTM that covers it, or a smaller polygon.")
    if miss > 0:
        flags.append(dict(rule="terrain", text=f"the DTM has no data in {miss*100:.1f}% of the polygon; "
                                               "ground there is copied from the nearest cell"))

    # step 1
    S1 = design_speed(p)
    P.s1 = S1
    L(f"Step 1: v* = {S1['vstar']:.2f} m/s, design speed {S1['v']:.1f} m/s, ramps +{S1['gup']:.3f} / -{S1['gdn']:.3f}, edge range {S1['edge_range']:.0f} m")
    if not S1["feasible"]:
        raise ValueError(f"Density target infeasible: v* = {S1['vstar']:.2f} < vmin. Levers: {S1['levers']}.")
    if not S1["range_ok"]:
        flags.append(dict(rule="range", text=f"edge slant range {S1['edge_range']:.0f} m exceeds {p.rmax:.0f} m"))

    # steps 2–3
    prog(0.03, "Steps 2–3: line field and guide surface")
    G = guide_function(T, poly, p, log=L)
    if G["a1_warn"]:
        flags.append(dict(rule="A1", text="contour direction turns by more than 90° inside the polygon (summit or bowl); consider splitting it"))
    prog(0.05, "Step 3: choosing lines")
    span = G["phi"][G["inP"]]
    n_est = max(2.0, float(span.max() - span.min()) * 1.3)       # expected number of lines

    def line_progress(n):
        prog(0.05 + 0.60 * min(1.0, n / n_est), f"Step 3: choosing line {n + 1}")
    lines, gaps, f3 = choose_lines(T, G, poly, p, S1["v"], log=L, progress=line_progress)
    flags += f3
    L(f"Step 3: {len(lines)} lines, {sum(l.length for l in lines)/1000:.1f} km")

    # step 4 (final, refined profiles)
    prog(0.65, "Step 4: altitude profiles")
    for k, ln in enumerate(lines):
        pr = solve_line(ln.g, p, S1["v"], refine=True)
        if pr is not None:
            ln.prof = pr

    # step 5
    prog(0.72, "Step 5: density")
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
    # step 6
    prog(0.82, "Step 6: directions and turns")
    path = order_and_turns(T, lines, p, log=L)
    P.path = path
    lt = sum(e["t1"] - e["t0"] for e in path if e["kind"] == "line")
    tt = sum(e["time"] for e in path if e["kind"] == "turn")
    L(f"Step 6: {lt:.1f} s of lines + {tt:.1f} s of turns = {(lt+tt)/60:.1f} min")

    # Step 6 may fly a line backwards, with its own profile: measure what is really flown
    flown = [SimpleNamespace(xy=e["xy"], z=e["z"]) for e in path if e["kind"] == "line"]
    rho, _ = compute_density(T, flown, cells, [e["v"] for e in path if e["kind"] == "line"], p)
    share = float((rho >= p.rho).mean())
    L(f"As flown: density target met on {share*100:.1f}% of cells")
    if share < 1:
        flags.append(dict(rule="density", text=f"{(1-share)*100:.1f}% of cells stay below {p.rho:.0f} pts/m² (usually slopes facing away from every line)"))
    P.density = dict(cells=cells, rho=rho, X=X, Y=Y, ins=ins, share0=share0, share=share,
                     line_time0=line_time0, line_time=line_time)
    off = [e for e in path if T.is_missing(e["xy"][:, 0], e["xy"][:, 1]).any()]
    if off:
        flags.append(dict(rule="terrain", text=f"{len(off)} lines or turns pass over ground the DTM does not "
                                               "cover; heights above ground there are guesses"))

    # step 7
    prog(0.92, "Step 7: splitting into scans")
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
    P.scans = scan_pieces(path, res)
    sorties = build_sorties(T, P.home, path, res, p) if P.home else []
    for s in sorties:
        flags += s["flags"]
        s["waypoints"] = sortie_waypoints(T, s, path, p)
    P.sorties = sorties
    # line flags
    for e in path_lines(path):
        k = e["line"]
        for f in e["prof"].get("flags", []):
            ff = dict(f)
            ff["line"] = k + 1
            flags.append(ff)
        if e["prof"].get("rule") == "R2":
            flags.append(dict(rule="R2", line=k + 1, text=f"line {k+1} slowed to {e['v']:.1f} m/s for steep ground"))
    P.lines, P.gaps, P.G, P.flags = lines, gaps, G, flags
    P.overlaps = []
    for k in range(len(lines) - 1):
        s, o, _ = pair_overlap(T, lines[k], lines[k + 1], p)
        P.overlaps.append(dict(a=k + 1, b=k + 2, s=s.tolist(), o=[None if not np.isfinite(x) else round(float(x), 3) for x in o],
                               min=round(float(np.nanmin(o)), 3) if np.isfinite(o).any() else None))
    P.runtime = time.time() - t_start
    L(f"Done in {P.runtime:.0f} s")
    prog(1.0, "Done")
    return P


def scan_pieces(path, split_res):
    """What each scan (one flight) flies, in flight order: per scan a dict with index, time [s]
    and pieces. A piece is a line stretch (kind "line", with line, v, s0, s1, kinds) or a turn
    (kind "turn", after), each with xy and z arrays. Where a line is cut between two scans,
    the second one repeats the last p.dc metres."""
    L = path_lines(path)
    turns = {e["after"]: e for e in path if e["kind"] == "turn"}
    out = []
    for n, m in enumerate(split_res["missions"], 1):
        pieces = []
        for k, s0, s1, turn_follows in m["strips"]:
            e = L[k]
            i0 = max(0, int(np.searchsorted(e["s"], s0 - 1e-6)))
            i1 = min(len(e["s"]) - 1, int(np.searchsorted(e["s"], s1 + 1e-6, side="right")) - 1)
            pieces.append(dict(kind="line", line=k, v=e["v"], s0=float(s0), s1=float(s1),
                               xy=e["xy"][i0:i1 + 1], z=e["z"][i0:i1 + 1], kinds=e["kinds"][i0:i1]))
            if turn_follows:
                pieces.append(dict(kind="turn", after=k, xy=turns[k]["xy"], z=turns[k]["z"]))
        out.append(dict(index=n, time=float(m["time"]), pieces=pieces))
    return out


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
