"""Runs the whole plan: terrain -> steps 1–7 -> sorties."""
import copy
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from shapely import contains_xy, transform as shapely_transform
from shapely.geometry import Polygon

from . import calm
from .params import Params, problems
from .terrain import build_terrain
from .profile import design_speed, joints_of
from .progress import cancel_scope, check
from .lines import grid_xy, guide_function, choose_lines, pair_overlap
from .density import cell_grid, compute_density, repair_speeds, reprofile_slowed, restore_overlaps
from .turns import flight, order_and_turns, turn_between
from .regions import order_regions, split_polygon
from .corridors import add_corridors, insert_lines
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
    if problems(p):
        raise ValueError(" ".join(problems(p)))
    p = p.effective()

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
    T = terrain or build_terrain(dtm_path, list(polygon.exterior.coords), res=p.grid, log=L)
    P.T = T
    poly = shapely_transform(polygon, lambda c: np.column_stack(T.from_src(c[:, 0], c[:, 1])))
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.geom_type != "Polygon":
        raise ValueError("The polygon crosses itself; draw it again.")
    P.poly = poly
    P.home = None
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

    S1 = design_speed(p)
    P.s1 = S1
    L(f"Step 1: v* = {S1['vstar']:.2f} m/s, design speed {S1['v']:.1f} m/s, ramps +{S1['gup']:.3f} / -{S1['gdn']:.3f}, edge range {S1['edge_range']:.0f} m")
    if p.calm and not S1["feasible"]:
        # the top of the band is the worst case, not the rule: the target must be reachable at the
        # desired height, and every line's own density decides its spacing and speed
        S1 = P.s1 = dict(design_speed(replace(p, hhi=p.h)), v=p.vmin)
    if not S1["feasible"]:
        raise ValueError(f"Density target infeasible: v* = {S1['vstar']:.2f} < vmin. Levers: {S1['levers']}.")
    if not S1["range_ok"]:
        flags.append(dict(rule="range", text=f"edge slant range {S1['edge_range']:.0f} m exceeds {p.rmax:.0f} m"))

    # terrain split: every region gets its own family of lines
    regs = [poly]
    if p.regions:
        prog(0.02, "Splitting the polygon by terrain")
        regs = split_polygon(T, poly, p, log=L)
    P.regions = regs
    groups = []
    for r, reg in enumerate(regs):
        f0, df = 0.05 + 0.60 * r / len(regs), 0.60 / len(regs)
        where = f" (region {r + 1} of {len(regs)})" if len(regs) > 1 else ""
        prog(f0, f"Steps 2–3: line field{where}")
        G = guide_function(T, reg, p, log=L, only_inside=len(regs) > 1)
        if G["a1_warn"]:
            flags.append(dict(rule="A1", text="contour direction turns by more than 90° inside the polygon"
                                              f"{where} (summit or bowl); consider splitting it"))
        span = G["phi"][G["inP"]]
        n_est = max(2.0, float(span.max() - span.min()) * 1.3)       # expected number of lines

        def line_progress(n):
            prog(f0 + 0.9 * df * min(1.0, n / n_est), f"Step 3: choosing line {n + 1}{where}")
        got, f3 = choose_lines(T, G, reg, p, S1["v"], log=L, progress=line_progress)
        flags += f3
        prog(f0 + 0.9 * df, f"Step 4: altitude profiles{where}")
        for ln in got:                                               # final, refined profiles
            ln.region = r
            ln.inP = contains_xy(poly, ln.xy[:, 0], ln.xy[:, 1])
            pr = ln.solve(p, S1["v"])
            if pr is not None:
                ln.prof = pr
        groups.append(got)
    lines = [ln for g in groups for ln in g]
    L(f"Step 3: {len(lines)} lines, {sum(ln.length for ln in lines)/1000:.1f} km")

    # step 5
    prog(0.68, "Step 5: density")
    X, Y, ins = cell_grid(poly, p.dens_cell)
    P.grid = SimpleNamespace(X=X, Y=Y, ins=ins)
    P.cells = cells = np.column_stack([X[ins], Y[ins], T.h(X[ins], Y[ins])])
    rho0, contrib = compute_density(T, lines, cells, [ln.prof["v"] for ln in lines], p)
    L(f"Step 5: density target met on {(rho0 >= p.rho).mean()*100:.1f}% of cells before repair")
    new_v = repair_speeds(lines, contrib, len(cells), p, log=L)
    slack = reprofile_slowed(T, lines, new_v, p, log=L)
    restore_overlaps(T, lines, slack, p, log=L)

    lines = order_regions(groups, p, turn_between, flight)
    if p.corridors:
        prog(0.80, "Side valleys")
        lines, extra = add_corridors(T, lines, poly, p, S1["v"], log=L)
        lines = insert_lines(lines, extra, p, turn_between, flight)
    P.base_flags = flags
    finish(P, lines, prog)
    if home_src:
        P = with_home(P, home_src, log=L)
    P.runtime = time.time() - t_start
    L(f"Done in {P.runtime:.0f} s")
    prog(1.0, "Done")
    return P


def finish(P, lines, prog=lambda f, text: None):
    """Everything that follows from the lines and their order: directions and turns, density as
    flown, scans, sorties and flags. Fills P in place. Also used after a line is edited."""
    T, p, cells = P.T, P.p, P.cells
    if not lines:
        raise ValueError("The plan needs at least one line.")

    def L(msg):
        P.log.append(msg)
    prog(0.82, "Step 6: directions and turns")
    P.lines = lines = list(lines)
    P.path = path = order_and_turns(T, lines, p, log=L)
    # Step 6 may fly a line backwards, with its own profile: from here on, lines as flown
    P.flown = flown = [e["obj"] for e in path_lines(path)]
    lt = sum(e["t1"] - e["t0"] for e in path if e["kind"] == "line")
    tt = sum(e["time"] for e in path if e["kind"] == "turn")
    L(f"Step 6: {lt:.1f} s of lines + {tt:.1f} s of turns = {(lt+tt)/60:.1f} min")
    flags = []
    for f in P.base_flags:
        f = dict(f)
        obj = f.pop("obj", None)
        if obj is not None:
            k = next((k for k, ln in enumerate(lines) if ln is obj or ln.c == obj.c and ln.region == obj.region
                      and not ln.valley and not obj.valley), None)
            if k is None:
                continue                                 # that line is gone
            f["line"] = k + 1
        flags.append(f)

    prog(0.88, "Step 5: density as flown")
    rho, _ = compute_density(T, flown, cells, [ln.prof["v"] for ln in flown], p)
    share = float((rho >= p.rho).mean())
    L(f"As flown: density target met on {share*100:.1f}% of cells")
    if share < 1:
        flags.append(dict(rule="density", text=f"{(1-share)*100:.1f}% of cells stay below {p.rho:.0f} pts/m²"))
    P.density = dict(cells=cells, rho=rho, X=P.grid.X, Y=P.grid.Y, ins=P.grid.ins, share=share)
    off = [e for e in path if T.is_missing(e["xy"][:, 0], e["xy"][:, 1]).any()]
    if off:
        flags.append(dict(rule="terrain", text=f"{len(off)} lines or turns pass over ground the DTM does not "
                                               "cover; heights above ground there are guesses"))

    prog(0.92, "Step 7: splitting into scans")
    res = split(path, p)
    if res is None:
        raise ValueError("No valid split into scans: the scan time is too short for the shortest allowed strip.")
    P.split, P.lower_bound = res, lower_bound(path, p)
    P.scans = scan_pieces(path, res)
    L(f"Step 7: {res['count']} scans, penalty {res['penalty']:.3f}, lower bound {P.lower_bound}")
    for e in path_lines(path):
        for f in e["prof"].get("flags", []):
            flags.append(dict(f, line=e["line"] + 1))
        if e["prof"].get("rule") == "R2":
            flags.append(dict(rule="R2", line=e["line"] + 1, text=f"slowed to {e['v']:.1f} m/s for steep ground"))
    P.mta = None
    if p.calm:
        # share of all pulses fired over the polygon, and per line
        per = calm.mta_share(T, flown, p)
        fired = np.array([ln.inP.sum() / ln.prof["v"] for ln in flown], float)
        P.mta = dict(share=float((per * fired).sum() / max(fired.sum(), 1e-9)), lines=per, range=calm.mta_range(p))
        if P.mta["share"] > 0.001:
            worst = ", ".join(str(k + 1) for k in np.argsort(-per)[:3] if per[k] > 0.001)
            flags.append(dict(rule="MTA", text=f"{100 * P.mta['share']:.1f}% of the pulses reach ground beyond the first MTA "
                              f"zone ({P.mta['range']:.0f} m), most on line {worst}: outer beams on slopes falling away. "
                              "A lower pulse rate or a smaller scan angle avoids it"))
    P.overlaps = []
    for k in range(len(flown) - 1):
        a, b = flown[k], flown[k + 1]
        if a.region != b.region or a.valley or b.valley:
            P.overlaps.append(None)                      # not side by side
            continue
        s, o, _ = pair_overlap(T, a, b, p)
        lo = round(float(np.nanmin(o)), 3) if np.isfinite(o).any() else None
        P.overlaps.append(dict(a=k + 1, b=k + 2, s=s, o=o, min=lo))
        if lo is not None and lo < p.omega - 0.005:
            flags.append(dict(rule="overlap", line=k + 1, text=f"side overlap with line {k + 2} falls to {lo*100:.0f}%"))
    P.line_flags = flags
    plan_sorties(P)
    return P


def plan_sorties(P):
    """Take-off, transit and landing around every scan, if there is a home point."""
    P.sorties = build_sorties(P.T, P.home, P.path, P.split, P.p) if P.home else []
    P.flags = list(P.line_flags)
    for s in P.sorties:
        P.flags += s["flags"]
        s["waypoints"] = sortie_waypoints(P.T, s, P.path, P.p)


def with_home(P, home, log=print):
    """A copy of the plan with another home point (x, y in the DTM's CRS; None = none). Lines and
    scans stay; only take-off, transit and landing are planned again."""
    Q = copy.copy(P)
    Q.home = tuple(float(c) for c in P.T.from_src(*home)) if home else None
    if Q.home and not P.T.inside(*Q.home, margin=50.0):
        # off the terrain grid: extend the grid to reach it (same UTM zone)
        ring = np.array(P.poly.exterior.coords)
        x, y = P.T.to_src(ring[:, 0], ring[:, 1])
        Q.T = build_terrain(P.T.path, list(zip(x, y)) + [home], res=P.p.grid, log=log, epsg=P.T.epsg)
    if Q.home and Q.T.is_missing(*Q.home):
        raise ValueError("The DTM has no data at that home point.")
    plan_sorties(Q)
    return Q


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
            pieces.append(dict(kind="line", line=k, v=e["v"], s0=float(s0), s1=float(s1), i0=i0, i1=i1,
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
            for j in rdp(np.column_stack([e["xy"], 2.0 * e["z"]])[i0:i1 + 1], 1.0):     # height to 0.5 m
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
