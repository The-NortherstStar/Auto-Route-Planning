"""Steps 2–3 (Paper C §4): contour line field, guide surface phi, greedy line choice."""
import math

import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree
from shapely import contains_xy
from skimage.measure import find_contours

from . import calm
from .profile import solve_line
from .progress import check


# ------------------------------------------------------------ line field + guide
def guide_function(T, poly, p, log=print, only_inside=False):
    """Line field and guide surface phi. only_inside: use just the slopes in and near the
    polygon (for one region of a split), so that neighbouring terrain does not bend the lines."""
    res = T.res
    sig = (p.lam / 2) / res
    gl = gaussian_filter(T.z, sig, mode="nearest")
    gy, gx = np.gradient(gl, res)
    X, Y = grid_xy(T)
    if only_inside:
        near = contains_xy(poly.buffer(50), X, Y)
        gx, gy = gx * near, gy * near
    Jxx = gaussian_filter(gx * gx, sig, mode="nearest")
    Jxy = gaussian_filter(gx * gy, sig, mode="nearest")
    Jyy = gaussian_filter(gy * gy, sig, mode="nearest")
    # doubled-angle vector and coherence
    d2x, d2y = Jxx - Jyy, 2 * Jxy
    mag = np.hypot(d2x, d2y) + 1e-12
    mu = Jxx + Jyy
    # global direction from J summed over the polygon
    inP = contains_xy(poly, X, Y)
    gx2, gy2 = d2x[inP].sum(), d2y[inP].sum()
    th_g = 0.5 * math.atan2(gy2, gx2)
    eps2 = 0.02 ** 2
    wgt = mu / (mu + eps2)
    Nx = wgt * d2x / mag + (1 - wgt) * math.cos(2 * th_g)
    Ny = wgt * d2y / mag + (1 - wgt) * math.sin(2 * th_g)
    th = 0.5 * np.arctan2(Ny, Nx)
    nx, ny = np.cos(th), np.sin(th)
    ngx, ngy = math.cos(th_g), math.sin(th_g)
    flip = nx * ngx + ny * ngy < 0
    nx[flip] *= -1
    ny[flip] *= -1
    # A1 check: field turning by more than 90 deg inside P
    dots = (nx * ngx + ny * ngy)[inP]
    a1_warn = bool((np.abs(dots) < 0.17).mean() > 0.02)
    # least-squares fit of grad phi to n/s0: Neumann Poisson, DCT-II
    fx, fy = nx / p.s0, ny / p.s0
    phi = poisson_neumann(fx, fy, res)
    log(f"Guide function solved on a {T.nx}×{T.ny} grid")
    return dict(phi=phi, nx=nx, ny=ny, heading_global=math.degrees(th_g), inP=inP, a1_warn=a1_warn)


def poisson_neumann(fx, fy, h):
    ny_, nx_ = fx.shape
    # rhs = Dx^T fx_edge + Dy^T fy_edge with forward differences
    fxe = 0.5 * (fx[:, 1:] + fx[:, :-1])
    fye = 0.5 * (fy[1:, :] + fy[:-1, :])
    rhs = np.zeros_like(fx)
    rhs[:, :-1] -= fxe / h
    rhs[:, 1:] += fxe / h
    rhs[:-1, :] -= fye / h
    rhs[1:, :] += fye / h
    R = dctn(rhs, type=2, norm="ortho")
    kx = np.arange(nx_)
    ky = np.arange(ny_)
    lx = (2 - 2 * np.cos(np.pi * kx / nx_)) / h ** 2
    ly = (2 - 2 * np.cos(np.pi * ky / ny_)) / h ** 2
    den = ly[:, None] + lx[None, :]
    den[0, 0] = 1.0
    P = R / den
    P[0, 0] = 0.0
    return idctn(P, type=2, norm="ortho")


def grid_xy(T):
    xs = T.x0 + np.arange(T.nx) * T.res
    ys = T.y0 + np.arange(T.ny) * T.res
    return np.meshgrid(xs, ys)


# ------------------------------------------------------------ polyline helpers
def resample(xy, ds):
    seg = np.hypot(*np.diff(xy, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] < ds:
        return xy[[0, -1]].astype(float)
    t = np.arange(0, s[-1] + 1e-9, ds)
    return np.column_stack([np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1])])


def curvature(xy):
    d = np.diff(xy, axis=0)
    ang = np.arctan2(d[:, 1], d[:, 0])
    da = np.angle(np.exp(1j * np.diff(ang)))
    ds = 0.5 * (np.hypot(*d[:-1].T) + np.hypot(*d[1:].T))
    k = np.zeros(len(xy))
    k[1:-1] = da / np.maximum(ds, 1e-9)
    return k


def turn_rate(xy):
    """Signed curvature [1/m] per sample, positive in a left turn, smoothed over the grid-scale
    noise of a traced line."""
    if len(xy) < 5:
        return np.zeros(len(xy))
    return gaussian_filter1d(curvature(xy), 4, mode="nearest")


def smooth_curvature(xy, rmin, ds=5.0, iters=4000):
    xy = resample(xy, ds)
    if len(xy) < 5:
        return xy
    # light global smoothing removes grid-scale wiggles from the contour tracer
    a, b = xy[0].copy(), xy[-1].copy()
    xy = np.column_stack([gaussian_filter1d(xy[:, 0], 4, mode="nearest"), gaussian_filter1d(xy[:, 1], 4, mode="nearest")])
    xy[0], xy[-1] = a, b
    xy = resample(xy, ds)
    for _ in range(iters):
        k = np.abs(curvature(xy))
        bad = np.where(k > 1.0 / rmin)[0]
        if not len(bad):
            break
        sel = np.zeros(len(xy), bool)
        for o in range(-6, 7):
            sel[np.clip(bad + o, 1, len(xy) - 2)] = True
        sel[0] = sel[-1] = False
        new = xy.copy()
        new[1:-1] = 0.5 * xy[1:-1] + 0.25 * (xy[:-2] + xy[2:])
        xy[sel] = new[sel]
    return xy


def normals_left(xy):
    t = np.gradient(xy, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    return np.column_stack([-t[:, 1], t[:, 0]])


# ------------------------------------------------------------ ray casting and density
def edge_distance(T, P3, dirs, alpha, rmax, step=2.0):
    """Horizontal distance from each nadir point to where the ray at angle alpha
    from nadir, leaning along dirs, hits the DTM."""
    tmax = rmax * math.sin(alpha)
    ts = np.arange(step, tmax + step, step)
    x = P3[:, None, 0] + dirs[:, None, 0] * ts[None, :]
    y = P3[:, None, 1] + dirs[:, None, 1] * ts[None, :]
    zr = P3[:, None, 2] - ts[None, :] / math.tan(alpha)
    gz = T.h(x, y)
    below = zr <= gz
    hit = below.any(axis=1)
    first = np.where(hit, below.argmax(axis=1), len(ts) - 1)
    # linear refine between the last free step and the hit
    i1 = first
    i0 = np.maximum(first - 1, 0)
    r = np.arange(len(P3))
    f0 = zr[r, i0] - gz[r, i0]
    f1 = zr[r, i1] - gz[r, i1]
    w = np.where((i1 > i0) & (f0 > f1), f0 / np.maximum(f0 - f1, 1e-9), 0.0)
    t_hit = ts[i0] + w * (ts[i1] - ts[i0])
    t_hit = np.where(first == 0, ts[0] * np.clip(f0, 0, 1), t_hit)
    return np.where(hit, t_hit, tmax)


def facing_cosine(T, vec, R, Q):
    """Cosine between the ground normal at Q and the direction back to the scanner (vec goes
    from the scanner to Q). Zero where the slope faces away: such ground gets no points."""
    N = T.normal(Q[:, 0], Q[:, 1])
    return np.maximum(-(vec / np.maximum(R, 1e-9)[:, None] * N).sum(1), 0.0)


def point_density(T, P3, Q, v, p):
    """Single-pass density fp cos i / (2 alpha v R) at ground points Q from nadir points P3
    (one P3 per Q). Zero outside the scan fan."""
    vec = Q - P3
    R = np.linalg.norm(vec, axis=1)
    d = np.hypot(vec[:, 0], vec[:, 1])
    dzv = -vec[:, 2]
    ok = (dzv > 0) & (np.arctan2(d, np.maximum(dzv, 1e-9)) <= p.alpha + 1e-6) & (R <= p.rmax)
    cosi = facing_cosine(T, vec, R, Q)
    rho = p.fp * cosi / (2 * p.alpha * v * np.maximum(R, 1e-9))
    return np.where(ok, rho, 0.0)


# ------------------------------------------------------------ one candidate line
class Line:
    """One survey line: ground track xy (every p.du metres), left normals, ground g and the
    altitude profile prof for flying it from xy[0] to xy[-1].

    floor / ceil: extra altitude limits per sample (None = the usual ones), kept whenever the
    profile is solved again, in either direction. region: number of the terrain region the
    line belongs to. valley: True for a line along a side valley."""

    def __init__(self, c, xy, nrm, g, prof, inP, floor=None, ceil=None, region=0, valley=False, cap=None):
        self.c, self.xy, self.nrm, self.g, self.inP = c, xy, nrm, g, inP
        self.floor, self.ceil, self.region, self.valley = floor, ceil, region, valley
        self.cap = cap               # altitude above which the fan leaves the first MTA zone, or None
        self.speed = None            # speed set by hand [m/s], or None
        self.lift = 0.0              # height band raised by hand [m]
        self.fixed_limits = floor is not None or ceil is not None      # limits set by the planner
        self.prof = prof
        self.s = np.arange(len(xy)) * 0.0
        if len(xy) > 1:
            self.s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])

    @property
    def prof(self):
        return self._prof

    @prof.setter
    def prof(self, prof):
        self._prof = prof
        self._back = None            # profile for flying it the other way
        self._flown_back = None      # and that line as flown
        self._mta = None             # share of pulses beyond the first MTA zone
        self._contrib = None         # (cells, contribution), kept by density.contribution

    @property
    def length(self):
        return float(self.s[-1])

    @property
    def z(self):
        return self.prof["z"]

    @property
    def P3(self):
        return np.column_stack([self.xy, self.z])

    def solve(self, p, v, floor=None, refine=True, min_flat=0.0):
        """Altitude profile at speed v within the line's own limits."""
        if self.floor is not None:
            floor = self.floor if floor is None else np.maximum(floor, self.floor)
        if p.calm:
            return calm.profile(self.g, p, v, floor=floor, ceil=self.ceil, cap=self.cap)
        return solve_line(self.g, p, v, floor=floor, refine=refine, min_flat=min_flat, ceil=self.ceil)

    def profile(self, direction, p):
        """Profile for flying the line forwards (0) or backwards (1), arrays in flight order."""
        if direction == 0:
            return self.prof
        if self._back is None:
            def rev(a):
                return None if a is None else a[::-1].copy()
            if p.calm:
                back = calm.reverse(self.prof, self.g, p) or calm.profile(
                    rev(self.g), p, self.prof["v"], floor=rev(self.floor), ceil=rev(self.ceil), cap=rev(self.cap))
            else:
                back = solve_line(rev(self.g), p, self.prof["v"], floor=rev(self.floor), ceil=rev(self.ceil))
            if back is None:
                back = dict(self.prof)
                back["z"] = self.prof["z"][::-1]
                back["kinds"] = [{"C": "D", "D": "C"}.get(k, k) for k in self.prof["kinds"][::-1]]
            back.setdefault("flags", [])
            self._back = back
        return self._back

    def flown(self, direction, p):
        """The line as flown in the given direction."""
        if direction == 0:
            return self
        if self._flown_back is not None:
            return self._flown_back
        F = Line(self.c, self.xy[::-1], -self.nrm[::-1], self.g[::-1], self.profile(1, p), self.inP[::-1],
                 region=self.region, valley=self.valley)
        F.speed, F.lift = self.speed, self.lift
        self._flown_back = F
        return F


def make_line(T, xy, poly, p, v, c=0.0, floor=None, ceil=None, refine=True, region=0, valley=False):
    """A line along the ground track xy (already spaced p.du), or None if it cannot be flown."""
    g, nrm = T.h(xy[:, 0], xy[:, 1]), normals_left(xy)
    L = Line(c, xy, nrm, g, None, contains_xy(poly, xy[:, 0], xy[:, 1]), floor=floor, ceil=ceil,
             region=region, valley=valley, cap=calm.mta_ceiling(T, xy, nrm, g, p) if p.calm and p.mta else None)
    prof = L.solve(p, v, refine=refine)
    if prof is None:
        return None
    L.prof = prof
    return L


def build_line(T, G, poly, c, p, v, refine=False):
    phi = G["phi"]
    best = None
    for cnt in find_contours(phi, c):
        if len(cnt) < 10:
            continue
        xy = np.column_stack([T.x0 + cnt[:, 1] * T.res, T.y0 + cnt[:, 0] * T.res])
        xy = smooth_curvature(xy, p.rmin)
        xy = resample(xy, p.du)
        if len(xy) < 5:
            continue
        nrm = normals_left(xy)
        w = p.hhi * math.tan(p.alpha)
        keep = (contains_xy(poly, xy[:, 0], xy[:, 1]) | contains_xy(poly, xy[:, 0] + w * nrm[:, 0], xy[:, 1] + w * nrm[:, 1])
                | contains_xy(poly, xy[:, 0] - w * nrm[:, 0], xy[:, 1] - w * nrm[:, 1]))
        if not keep.any():
            continue
        idx = np.where(keep)[0]
        ext = int(round(p.runout / p.du))
        i0, i1 = max(0, idx[0] - ext), min(len(xy) - 1, idx[-1] + ext)
        if best is None or (i1 - i0) > best[1] - best[0]:
            best = (i0, i1, xy, nrm)
    if best is None:
        return None
    i0, i1, xy, nrm = best
    xy, nrm = xy[i0:i1 + 1], nrm[i0:i1 + 1]
    if len(xy) < 8:
        return None
    # orient the normal toward increasing phi
    mid = len(xy) // 2
    e = 3 * T.res
    from scipy.ndimage import map_coordinates

    def phi_at(x, y):
        return map_coordinates(phi, [[(y - T.y0) / T.res], [(x - T.x0) / T.res]], order=1)[0]
    if phi_at(*(xy[mid] + e * nrm[mid])) < phi_at(*(xy[mid] - e * nrm[mid])):
        nrm = -nrm
    L = make_line(T, xy, poly, p, v, c=c, refine=refine)
    if L is not None:
        L.nrm = nrm
    return L


# ------------------------------------------------------------ pair tests
def pair_overlap(T, A, B, p, stride=4):
    """Side overlap along A toward B: (dA + dB - D) / (dA + dB), at A's samples inside P."""
    idx = np.where(A.inP)[0][::stride]
    if not len(idx):
        idx = np.arange(0, len(A.xy), stride)
    tree = cKDTree(B.xy)
    D, j = tree.query(A.xy[idx])
    q = B.xy[j]
    dirA = (q - A.xy[idx]) / np.maximum(D, 1e-9)[:, None]
    dA = edge_distance(T, A.P3[idx], dirA, p.alpha, p.rmax)
    dB = edge_distance(T, B.P3[j], -dirA, p.alpha, p.rmax)
    o = (dA + dB - D) / np.maximum(dA + dB, 1e-9)
    # ignore samples whose nearest point is an end of B (line ended)
    valid = (j > 0) & (j < len(B.xy) - 1)
    o = np.where(valid, o, np.nan)
    return A.s[idx], o, dict(idx=idx, j=j, D=D, dA=dA, dB=dB)


def pair_density_share(T, A, B, poly, p, info, step=5.0):
    """Share of points between A and B (inside P) reaching rho from these two lines at vmin."""
    idx, j, D = info["idx"], info["j"], info["D"]
    ok = 0
    tot = 0
    for a_i, b_i, Dk in zip(idx, j, D):
        if not (0 < b_i < len(B.xy) - 1):
            continue
        pa, pb = A.xy[a_i], B.xy[b_i]
        n = max(2, int(Dk / step))
        t = np.linspace(0, 1, n + 1)[1:-1]
        pts = pa[None, :] + t[:, None] * (pb - pa)[None, :]
        ins = contains_xy(poly, pts[:, 0], pts[:, 1])
        if not ins.any():
            continue
        pts = pts[ins]
        Q = np.column_stack([pts, T.h(pts[:, 0], pts[:, 1])])
        rA = point_density(T, np.repeat(A.P3[a_i][None], len(Q), 0), Q, p.vmin, p)
        rB = point_density(T, np.repeat(B.P3[b_i][None], len(Q), 0), Q, p.vmin, p)
        ok += int(((rA + rB) >= p.rho).sum())
        tot += len(Q)
    return ok / tot if tot else 1.0


def covered_beyond(T, G, L, poly, p, side=+1):
    """True if every polygon grid point on the given side of L (by phi) lies inside L's swath."""
    phi = G["phi"]
    X, Y = grid_xy(T)
    inP = G["inP"]
    mask = inP & ((phi - L.c) * side > 0)
    if not mask.any():
        return True
    pts = np.column_stack([X[mask], Y[mask]])
    tree = cKDTree(L.xy)
    d, j = tree.query(pts)
    dirs = L.nrm[j] * side
    edge = edge_distance(T, L.P3[j], dirs, p.alpha, p.rmax)
    end = (j == 0) | (j == len(L.xy) - 1)
    return bool(np.all((d <= edge) | end & (d <= edge + p.runout)))


# ------------------------------------------------------------ greedy (Paper C §4.3)
def choose_lines(T, G, poly, p, v, log=print, progress=None):
    phi = G["phi"]
    vals = phi[G["inP"]]
    cmin, cmax = float(vals.min()), float(vals.max())
    flags = []
    # half a spacing in from the edge; closer where steep ground makes that swath too narrow
    L0 = None
    for part in (0.5, 0.4, 0.3, 0.2, 0.1, 0.02):
        check()
        L = build_line(T, G, poly, cmin + part, p, v)
        if L is None:
            continue
        L0 = L0 or L
        if covered_beyond(T, G, L, poly, p, side=-1):
            L0 = L
            break
    else:
        L = None
    if L0 is None:
        raise RuntimeError("Could not build the first line; is the polygon inside the terrain?")
    lines = [L0]
    if L is None:
        flags.append(dict(rule="coverage", obj=L0, text="a strip of the polygon beside this line may stay uncovered"))
    delta, nbis = 0.05, 7
    while not covered_beyond(T, G, lines[-1], poly, p, side=+1) and lines[-1].c < cmax + 1:
        A = lines[-1]
        if progress:
            progress(len(lines))

        def test(cc):
            check()
            B = build_line(T, G, poly, cc, p, v)
            if B is None:
                return None, -1, -1
            s, o, info = pair_overlap(T, A, B, p)
            omin = float(np.nanmin(o)) if np.isfinite(o).any() else 1.0
            r = pair_density_share(T, A, B, poly, p, info)
            return B, omin, r

        B, o, r = test(A.c + 1.0)
        bound = "overlap" if (B is None or o < p.omega) else ("density" if r < p.qstar else "nominal spacing")
        if B is None or not (o >= p.omega and r >= p.qstar):
            lo, hi = A.c + delta, A.c + 1.0
            Bl, ol, rl = test(lo)
            if Bl is None or not (ol >= p.omega and rl >= p.qstar):
                flags.append(dict(rule="gap", obj=A, text=f"next line is at minimum spacing, still overlap {ol:.2f}, density share {rl:.2f}"))
                B, o, r = Bl, ol, rl
                bound = "minimum spacing (flagged)"
            else:
                B, o, r = Bl, ol, rl
                for _ in range(nbis):
                    mid = 0.5 * (lo + hi)
                    Bm, om, rm = test(mid)
                    if Bm is not None and om >= p.omega and rm >= p.qstar:
                        lo, B, o, r = mid, Bm, om, rm
                    else:
                        hi = mid
                        if Bm is not None:
                            bound = "density" if om >= p.omega else "overlap"
            if B is None:
                break
        lines.append(B)
        log(f"Line {len(lines)}: gap {B.c - A.c:.2f}, overlap {o:.3f}, density share {r:.3f} ({bound})")
        if len(lines) > 80:
            flags.append(dict(rule="stop", text="stopped at 80 lines"))
            break
    return lines, flags
