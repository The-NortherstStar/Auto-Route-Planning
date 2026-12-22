"""Step 7 (Paper C §8): cut the single path into missions of at most K seconds,
the "running movie", by an exact shortest-path DP over candidate cuts."""
import numpy as np

from .progress import check


def path_lines(path):
    return [e for e in path if e["kind"] == "line"]


def candidates(path, p):
    """Cuts in path order. ('start',), ('mid', k, s), ('turn', k) = after line k, ('end',)."""
    L = path_lines(path)
    c = [("start",)]
    for k, e in enumerate(L):
        ln = e["length"]
        s = p.cut_step
        while s < ln - p.cut_step / 2:
            c.append(("mid", k, s))
            s += p.cut_step
        if k < len(L) - 1:
            c.append(("turn", k))
    c.append(("end",))
    return c


def _tau(L, k, s):
    return L[k]["t0"] + s / L[k]["v"]


def window(L, a, b, p):
    """Mission from cut a to cut b: (start time, end time, strips) or None if not a valid order."""
    n = len(L)
    if a[0] == "start":
        ka, sa = 0, 0.0
    elif a[0] == "mid":
        ka, sa = a[1], max(0.0, a[2] - p.dc)
    elif a[0] == "turn":
        ka, sa = a[1] + 1, 0.0
    else:
        return None
    if b[0] == "end":
        kb, sb = n - 1, L[n - 1]["length"]
    elif b[0] == "mid":
        kb, sb = b[1], b[2]
    elif b[0] == "turn":
        kb, sb = b[1], L[b[1]]["length"]
    else:
        return None
    if kb < ka or (kb == ka and sb <= sa):
        return None
    strips = []
    for k in range(ka, kb + 1):
        s0 = sa if k == ka else 0.0
        s1 = sb if k == kb else L[k]["length"]
        strips.append((k, s0, s1, k < kb))  # last flag: a turn follows inside the mission
    return _tau(L, ka, sa), _tau(L, kb, sb), strips


def mission_cost(T, strips, L, p, lamM):
    pen = 0.0
    for k, s0, s1, turn_follows in strips:
        ln = s1 - s0
        whole = s0 <= 1e-6 and s1 >= L[k]["length"] - 1e-6
        if whole:
            continue
        if ln < p.lhard:
            return None
        pen += (1 + (1 if turn_follows else 0)) * (max(0.0, p.lref - ln) / p.lref) ** 2
    pen += (max(0.0, 0.6 * p.K - T) / (0.6 * p.K)) ** 2
    return lamM + pen, pen


def split(path, p, lamM=None, lref=None):
    lamM = p.lamM if lamM is None else lamM
    if lref is not None:
        from dataclasses import replace
        p = replace(p, lref=lref)
    L = path_lines(path)
    C = candidates(path, p)
    nC = len(C)
    # end time of each cut used as an end
    best = np.full(nC, np.inf)
    prev = np.full(nC, -1)
    win = {}
    best[0] = 0.0
    for i in range(nC - 1):
        check()
        if not np.isfinite(best[i]) or C[i][0] == "end":
            continue
        for j in range(i + 1, nC):
            w = window(L, C[i], C[j], p)
            if w is None:
                continue
            t0, t1, strips = w
            T = t1 - t0
            if T > p.K + 1e-9:
                break
            mc = mission_cost(T, strips, L, p, lamM)
            if mc is None:
                continue
            c, pen = mc
            if best[i] + c < best[j]:
                best[j] = best[i] + c
                prev[j] = i
                win[j] = (i, t0, t1, strips, pen)
    if not np.isfinite(best[-1]):
        return None
    seq = []
    j = nC - 1
    while j > 0:
        i, t0, t1, strips, pen = win[j]
        seq.append(dict(start_cut=C[i], end_cut=C[j], t0=t0, t1=t1, time=t1 - t0, strips=strips, penalty=pen))
        j = i
    seq = seq[::-1]
    return dict(missions=seq, penalty=float(sum(m["penalty"] for m in seq)), count=len(seq))


def lower_bound(path, p):
    lt = sum(e["t1"] - e["t0"] for e in path if e["kind"] == "line")
    tt = sorted([e["time"] for e in path if e["kind"] == "turn"], reverse=True)
    m = 1
    while True:
        if m * p.K >= lt + sum(tt) - sum(tt[:m - 1]):
            return m
        m += 1


def describe_cut(c, L, end=False):
    if c[0] == "start":
        return "start of line 1"
    if c[0] == "end":
        return f"end of line {len(L)}"
    if c[0] == "turn":
        k = c[1]
        return f"end of line {k+1}" if end else f"start of line {k+2}"
    return f"line {c[1]+1} at {c[2]:.0f} m"
