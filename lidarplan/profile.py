"""Step 1 (speed from density) and Step 4 (fixed-rate altitude profile), Paper C §3 and §5.

A profile is made only of level flats, climbs at +w_up/v and descents at -w_dn/v.
It stays in [g+hlo, closed(g+hhi)], uses the fewest pieces, and among those the longest
shortest flat. Solved exactly on a lattice by dynamic programming."""
import math
from fractions import Fraction

import numpy as np

from .progress import check

INF = 1 << 30


# ---------------------------------------------------------------- step 1
def design_speed(p):
    a = p.alpha
    vstar = p.fp / (2 * a * p.hhi * p.rho * (1 + (1 - 2 * p.omega) ** 2 * math.tan(a) ** 2))
    v = min(p.vmax, math.floor(vstar * 10 + 1e-9) / 10)
    edge_range = p.hhi / math.cos(a)
    return dict(vstar=vstar, v=v, feasible=vstar >= p.vmin, edge_range=edge_range,
                range_ok=edge_range <= p.rmax, gup=p.wup / v, gdn=p.wdn / v, s0=p.s0,
                levers="raise the pulse rate, lower the AGL ceiling, or raise the overlap" if vstar < p.vmin else "")


def floor01(x):
    return math.floor(x * 10 + 1e-9) / 10


# ---------------------------------------------------------------- lattice DP
def rate_ratio(wup, wdn, maxden=9):
    fr = Fraction(wup / wdn).limit_denominator(maxden)
    return fr.numerator, fr.denominator  # climb steps a, descent steps b per sample


def _dp(Lk, Uk, a, b, mF):
    """Fewest-link fixed-rate path on integer levels. Lk/Uk: allowed level range per sample.
    Moves per sample: 0 (flat), +a (climb), -b (descent). Climb and descent must be
    separated by a flat. Every interior flat lasts >= mF steps (end flats are free).
    Returns (links, levels, kinds) or (None, None, None) if infeasible."""
    n = len(Lk)
    mF = max(1, int(mF))
    lo = Lk.copy()
    W = (Uk - Lk + 1)
    if (W <= 0).any():
        return None, None, None

    def take(arr, alo, ks):
        idx = ks - alo
        ok = (idx >= 0) & (idx < arr.shape[-1])
        out = np.full(ks.shape if arr.ndim == 1 else (arr.shape[0],) + ks.shape, INF, dtype=np.int64)
        if arr.ndim == 1:
            out[ok] = arr[idx[ok]]
        else:
            out[:, ok] = arr[:, idx[ok]]
        return out

    # state arrays at sample 0: S (start) = 0 links
    S = np.zeros(W[0], np.int64)
    C = np.full(W[0], INF, np.int64)
    D = np.full(W[0], INF, np.int64)
    F = np.full((mF, W[0]), INF, np.int64)  # F[r-1] = flat with run r (r=mF saturated)
    preds = []
    for i in range(n - 1):
        alo, nlo = lo[i], lo[i + 1]
        ks = np.arange(nlo, nlo + W[i + 1])
        Fs = F[mF - 1]
        Si = S if i == 0 else None
        # climb into k from k-a
        cC, cF, = take(C, alo, ks - a), take(Fs, alo, ks - a) + 1
        cands = [cC, cF]
        if Si is not None:
            cands.append(take(Si, alo, ks - a) + 1)
        stk = np.stack(cands)
        pc = stk.argmin(0).astype(np.int8)
        nC = stk.min(0)
        # descent into k from k+b
        dD, dF = take(D, alo, ks + b), take(Fs, alo, ks + b) + 1
        cands = [dD, dF]
        if Si is not None:
            cands.append(take(Si, alo, ks + b) + 1)
        stk = np.stack(cands)
        pd = stk.argmin(0).astype(np.int8)
        nD = stk.min(0)
        # flats
        fC, fD = take(C, alo, ks) + 1, take(D, alo, ks) + 1
        p1 = (fD < fC).astype(np.int8)
        nF = np.full((mF, len(ks)), INF, np.int64)
        f1 = np.minimum(fC, fD)
        Fprev = take(F, alo, ks)
        if mF == 1:
            cands = [f1, Fprev[0]]
            if Si is not None:
                cands.append(take(Si, alo, ks) + 1)
            stk = np.stack(cands)
            ps = stk.argmin(0).astype(np.int8)
            nF[0] = stk.min(0)
        else:
            nF[0] = f1
            nF[1:mF - 1] = Fprev[0:mF - 2]
            cands = [Fprev[mF - 2], Fprev[mF - 1]]
            if Si is not None:
                cands.append(take(Si, alo, ks) + 1)
            stk = np.stack(cands)
            ps = stk.argmin(0).astype(np.int8)
            nF[mF - 1] = stk.min(0)
        preds.append((pc, pd, p1, ps))
        C, D, F = nC, nD, nF
    # end: any state; a short final flat is allowed
    best = min(C.min(), D.min(), F.min())
    if best >= INF:
        return None, None, None
    # pick end state
    if C.min() == best:
        st, r, j = "C", 0, int(C.argmin())
    elif D.min() == best:
        st, r, j = "D", 0, int(D.argmin())
    else:
        rr, jj = np.unravel_index(int(F.argmin()), F.shape)
        st, r, j = "F", int(rr), int(jj)
    k = lo[n - 1] + j
    levels = np.empty(n, np.int64)
    kinds = []
    levels[n - 1] = k
    for i in range(n - 2, -1, -1):
        pc, pd, p1, ps = preds[i]
        j = k - lo[i + 1]
        kinds.append(st)
        if st == "C":
            src = pc[j]
            k = k - a
            st, r = ("C", 0) if src == 0 else (("F", mF - 1) if src == 1 else ("S", 0))
        elif st == "D":
            src = pd[j]
            k = k + b
            st, r = ("D", 0) if src == 0 else (("F", mF - 1) if src == 1 else ("S", 0))
        else:  # flat, level unchanged
            if r == 0:
                if mF == 1:
                    src = ps[j]
                    st, r = (("C", 0) if p1[j] == 0 else ("D", 0)) if src == 0 else (("F", 0) if src == 1 else ("S", 0))
                else:
                    st, r = ("C", 0) if p1[j] == 0 else ("D", 0)
            elif r < mF - 1:
                r -= 1
            else:
                src = ps[j]
                st, r = ("F", mF - 2) if src == 0 else (("F", mF - 1) if src == 1 else ("S", 0))
        levels[i] = k
        if st == "S" and i != 0:
            return None, None, None
    kinds = kinds[::-1]  # kinds[i] = move from sample i to i+1
    return int(best), levels, kinds


def joints_of(kinds):
    j = [0]
    for i in range(1, len(kinds)):
        if kinds[i] != kinds[i - 1]:
            j.append(i)
    j.append(len(kinds))
    return j


def required_gradients(L, U, du):
    """gamma_up_req = max_{u<s} (L(s)-U(u))/(s-u); gamma_dn_req = max_{u<s} (L(u)-U(s))/(s-u)."""
    n = len(L)
    gu = gd = 0.0
    idx = np.arange(n)
    step = 400
    for i0 in range(0, n, step):
        i = idx[i0:i0 + step, None]
        s = idx[None, :]
        d = (s - i) * du
        m = d > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            up = np.where(m, (L[None, :] - U[i]) / d, -np.inf)
            dn = np.where(m, (L[i] - U[None, :]) / d, -np.inf)
        gu = max(gu, float(up.max()))
        gd = max(gd, float(dn.max()))
    return gu, gd


def least_envelope(L, gup, gdn, du):
    """Pointwise least slope-bounded profile above L (Paper A eq. 9)."""
    z = L.copy()
    for i in range(len(z) - 2, -1, -1):
        z[i] = max(z[i], z[i + 1] - gup * du)
    for i in range(1, len(z)):
        z[i] = max(z[i], z[i - 1] - gdn * du)
    return z


def _solve_fixed(g, v, p, floor=None, ceil=None, min_flat=0.0):
    """One DP at speed v. Returns profile dict or None."""
    check()
    du = p.du
    gup = p.wup / v
    a, b = rate_ratio(p.wup, p.wdn)
    dz = gup * du / a
    L = g + p.hlo
    if floor is not None:
        L = np.maximum(L, floor)
    U = ceil if ceil is not None else close_ceiling(g + p.hhi, p)
    zref = float(L.min()) - 5 * dz
    Lk = np.ceil((L + 0.05 - zref) / dz).astype(np.int64)
    Uk = np.floor((U - 0.05 - zref) / dz).astype(np.int64)
    mF = int(math.ceil(min_flat / du)) if min_flat > 0 else 1
    links, levels, kinds = _dp(Lk, Uk, a, b, mF)
    if links is None:
        return None
    z = zref + levels * dz
    return dict(z=z, kinds=kinds, links=links, v=v, gup=gup, gdn=b * dz / du)


def close_ceiling(U, p):
    """Morphological closing with windows kept inside the line (Paper A eq. 7)."""
    from numpy.lib.stride_tricks import sliding_window_view
    n = len(U)
    m = max(1, int(round(p.Lmin / p.du)) + 1)
    if n <= m:
        return U.copy()
    Up = np.concatenate([np.full(m - 1, -np.inf), U, np.full(m - 1, -np.inf)])  # windows may stick out of the line
    M = sliding_window_view(Up, m).max(axis=1)          # M[j] = max over window starting at j-(m-1)
    out = sliding_window_view(M, m).min(axis=1)         # min over windows containing i
    return np.maximum(out[:n], U)


def shortest_flat(prof, du, n):
    kinds = prof["kinds"]
    j = joints_of(kinds)
    best = math.inf
    for s, e in zip(j[:-1], j[1:]):
        if kinds[s] == "F" and s > 0 and e < n - 1:
            best = min(best, (e - s) * du)
    return best


def best_profile(g, v, p, floor=None, ceil=None, refine=True, min_flat=0.0):
    """Fewest links, then bisect on the shortest allowed flat (Paper C §5.3)."""
    base = _solve_fixed(g, v, p, floor, ceil, min_flat=min_flat)
    if base is None:
        return None
    if refine and base["links"] > 2:
        lo_s, hi_s = max(1, int(math.ceil(min_flat / p.du))), len(g)
        best = base
        while hi_s - lo_s > 1:
            mid = (lo_s + hi_s) // 2
            r = _solve_fixed(g, v, p, floor, ceil, min_flat=mid * p.du)
            if r is not None and r["links"] == base["links"]:
                lo_s, best = mid, r
            else:
                hi_s = mid
        base = best
    base["shortest_flat"] = shortest_flat(base, p.du, len(g))
    return base


def solve_line(g, p, v_design, floor=None, refine=True, min_flat=0.0, ceil=None):
    """Profile one line in its flight direction with the steep-terrain table R1–R4. floor and
    ceil are altitudes per sample; ceil replaces the usual ceiling (g + hhi, pits closed)."""
    L = g + p.hlo if floor is None else np.maximum(g + p.hlo, floor)
    Uc = close_ceiling(g + p.hhi, p) if ceil is None else np.maximum(ceil, L + 0.2)
    gu_req, gd_req = required_gradients(L, Uc, p.du)
    v = v_design
    q = max(gu_req / (p.wup / v), gd_req / (p.wdn / v))
    flags = []
    rule = "R1"
    if q > 1:
        cand = []
        if gu_req > 0:
            cand.append(p.wup / gu_req)
        if gd_req > 0:
            cand.append(p.wdn / gd_req)
        v_need = floor01(min(cand)) if cand else v
        if v_need >= p.vmin:
            rule, v = "R2", min(v, v_need)
        else:
            rule, v = "R4", p.vmin
            flags.append(dict(rule="R3", text="gradient too steep even at minimum speed; bending the line is not implemented, ceiling relaxed instead (R4)"))
    prof = best_profile(g, v, p, floor, Uc, refine, min_flat) if rule != "R4" else None
    if prof is None:
        # R4: relax the ceiling where the least slope-bounded envelope needs it, 1 m steps
        rule = "R4"
        zs = least_envelope(L, p.wup / v, p.wdn / v, p.du)
        for delta in list(range(1, 11)) + list(range(12, 61, 3)):
            ceil = np.maximum(Uc, zs + delta)
            prof = best_profile(g, v, p, floor, ceil, refine, min_flat)
            if prof is not None:
                break
        if prof is None:
            return None
    prof.update(rule=rule, q=q, gu_req=gu_req, gd_req=gd_req, flags=flags)
    agl = prof["z"] - g
    prof["agl_min"], prof["agl_max"] = float(agl.min()), float(agl.max())
    above = agl > p.hhi + 1.5
    if rule == "R4" and above.any():
        idx = np.where(above)[0]
        prof["flags"].append(dict(rule="R4", s0=float(idx[0] * p.du), s1=float(idx[-1] * p.du),
                                  max_agl=round(float(agl.max()), 1),
                                  text=f"ceiling relaxed: up to {agl.max():.0f} m AGL"))
    return prof
