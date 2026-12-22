"""Change the lines of a finished plan. Every function takes a plan and returns a new one; the
old plan stays valid (undo = go back to it). An edited line gets a new altitude profile by the
same rules as in planning, and turns, density, scans and sorties are worked out again."""
import copy
import math

import numpy as np

from .corridors import insert_lines
from .lines import make_line, resample, smooth_curvature
from .pipeline import finish
from .profile import close_ceiling
from .turns import flight, turn_between

MIN_LINE = 50.0         # shortest line that can be left [m]


def rebuild(P, lines, prog=lambda f, text: None):
    Q = copy.copy(P)
    Q.log = list(P.log)
    return finish(Q, lines, prog)


def _replace(P, k, L, prog):
    return rebuild(P, P.lines[:k] + [L] + P.lines[k + 1:], prog)


def _remake(P, L, xy, v=None):
    """Line L on a new ground track, keeping its own limits (as heights above ground)."""
    if not np.all(P.T.inside(xy[:, 0], xy[:, 1], margin=P.T.res)):
        raise ValueError("The line would leave the terrain that was loaded for this plan.")

    def carry(limit):
        if limit is None:
            return None
        j = [int(np.argmin(np.hypot(*(L.xy - q).T))) for q in xy]
        return P.T.h(xy[:, 0], xy[:, 1]) + (limit - L.g)[j]
    M = make_line(P.T, xy, P.poly, P.p, v or L.speed or L.prof["v"], c=L.c, floor=carry(L.floor),
                  ceil=carry(L.ceil), region=L.region, valley=L.valley)
    if M is None:
        raise ValueError("No altitude profile fits that line.")
    M.speed, M.lift, M.fixed_limits = L.speed, L.lift, L.fixed_limits
    return M


def bend_track(xy, i, move, p):
    """Ground track with sample i pulled by `move` (dx, dy); the pull fades out along the line,
    slowly enough to keep the smallest line radius."""
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    reach = max(200.0, 1.1 * math.pi * math.sqrt(math.hypot(*move) * p.rmin / 2))
    u = np.clip(np.abs(s - s[i]) / reach, 0, 1)
    out = xy + (0.5 * (1 + np.cos(math.pi * u)))[:, None] * np.asarray(move, float)
    # smoothing and resampling lose a few metres at the end: run on straight first, then cut there
    tail = out[-1] - out[-min(5, len(out))]
    tail = out[-1] + tail / np.linalg.norm(tail) * np.arange(p.du, 20.0, p.du)[:, None]
    new = resample(smooth_curvature(np.vstack([out, tail]), p.rmin), p.du)
    last = len(new) - 24 + int(np.argmin(np.hypot(*(new[-24:] - out[-1]).T))) if len(new) > 24 else len(new) - 1
    return new[:last + 1]


def move_end_track(xy, end, to, p):
    """Ground track cut back or run on straight so that its first (end = 0) or last (end = 1)
    point comes nearest to `to`."""
    f = xy[::-1] if end == 0 else xy
    to = np.asarray(to, float)
    out = f[-1] - f[-min(5, len(f))]
    out = out / np.linalg.norm(out)
    more = float((to - f[-1]) @ out)
    if more > 0:
        n = int(more / p.du)
        f = np.vstack([f, f[-1] + out * (np.arange(1, n + 1) * p.du)[:, None]]) if n else f
    else:
        keep = max(int(MIN_LINE / p.du), int(np.argmin(np.hypot(*(f - to).T)))) + 1
        f = f[:keep]
    return f[::-1].copy() if end == 0 else f.copy()


def set_track(P, k, xy, prog=lambda f, text: None):
    """Fly line k along another ground track (from bend_track or move_end_track)."""
    return _replace(P, k, _remake(P, P.lines[k], xy), prog)


def bend(P, k, i, move, prog=lambda f, text: None):
    """Pull sample i of line k sideways by move (dx, dy) in metres."""
    return set_track(P, k, bend_track(P.lines[k].xy, i, move, P.p), prog)


def move_end(P, k, end, to, prog=lambda f, text: None):
    """Shorten or lengthen line k at its first (0) or last (1) point."""
    return set_track(P, k, move_end_track(P.lines[k].xy, end, to, P.p), prog)


def set_speed(P, k, v, prog=lambda f, text: None):
    """Fly line k at v m/s (slower where the ground is too steep for it)."""
    if not P.p.vmin <= v <= P.p.vmax:
        raise ValueError(f"The speed must be between {P.p.vmin:g} and {P.p.vmax:g} m/s.")
    L = copy.copy(P.lines[k])
    L.speed = v
    return _replace(P, k, _remake(P, L, L.xy, v), prog)


def set_lift(P, k, lift, prog=lambda f, text: None):
    """Fly line k with its height band raised by `lift` metres (0 = the planned band). The AGL
    floor is a safety limit, so a line cannot be lowered below it."""
    if lift < 0:
        raise ValueError("A line cannot be lowered below the AGL floor.")
    L, p = P.lines[k], P.p
    up = lift - L.lift
    M = copy.copy(L)
    if lift == 0 and L.lift and not L.fixed_limits:
        M.floor = M.ceil = None
    else:
        M.floor = (L.g + p.hlo if L.floor is None else L.floor) + up
        M.ceil = (close_ceiling(L.g + p.hhi, p) if L.ceil is None else L.ceil) + up
    M.lift = lift
    return _replace(P, k, _remake(P, M, L.xy), prog)


def delete(P, ks, prog=lambda f, text: None):
    keep = [L for k, L in enumerate(P.lines) if k not in set(ks)]
    if not keep:
        raise ValueError("The plan needs at least one line.")
    return rebuild(P, keep, prog)


def add(P, points, prog=lambda f, text: None):
    """Add a line through the points [(x, y)]; it goes where it adds the least turn time."""
    xy = np.asarray(points, float)
    if len(xy) < 2 or np.hypot(*np.diff(xy, axis=0).T).sum() < MIN_LINE:
        raise ValueError(f"A line must be at least {MIN_LINE:.0f} m long.")
    xy = resample(smooth_curvature(resample(xy, 5.0), P.p.rmin), P.p.du)
    if not np.all(P.T.inside(xy[:, 0], xy[:, 1], margin=P.T.res)):
        raise ValueError("The line would leave the terrain that was loaded for this plan.")
    region = min([L.region for L in P.lines] + [0]) - 1            # not beside any other line
    L = make_line(P.T, xy, P.poly, P.p, P.s1["v"], c=math.nan, region=region)
    if L is None:
        raise ValueError("No altitude profile fits that line.")
    return rebuild(P, insert_lines(P.lines, [L], P.p, turn_between, flight), prog)
