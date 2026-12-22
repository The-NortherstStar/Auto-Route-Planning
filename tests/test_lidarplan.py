"""The Paper C planner package: its steps, terrain from any DTM, and a whole small plan."""
import functools
import math
import os
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_ROOT, os.path.join(_ROOT, 'tests')]

import numpy as np                                                          # noqa: E402
import pytest                                                               # noqa: E402
from scipy.ndimage import gaussian_filter1d                                 # noqa: E402
from types import SimpleNamespace                                           # noqa: E402

from lidarplan.density import line_contrib                                  # noqa: E402
from lidarplan.lines import point_density                                   # noqa: E402
from lidarplan.params import Params                                         # noqa: E402
from lidarplan.pipeline import run                                          # noqa: E402
from lidarplan.profile import close_ceiling, design_speed, joints_of, solve_line  # noqa: E402
from lidarplan.progress import Cancelled                                    # noqa: E402
from lidarplan.terrain import Terrain, build_terrain                        # noqa: E402
from lidarplan.turns import dubins, dubins_sample                           # noqa: E402
from lidarplan_site import CX, CY, ground, hexagon, write_dtm               # noqa: E402

quiet = dict(log=lambda m: None)


# ------------------------------------------------------------ the original project's tests
def test_step1_matches_paper():
    d = design_speed(Params())
    assert abs(d["vstar"] - 7.91) < 0.01
    assert d["v"] == 7.9
    assert abs(d["gup"] - 0.316) < 1e-3 and abs(d["gdn"] - 0.190) < 1e-3
    assert round(d["edge_range"]) == 179
    assert abs(d["s0"] - 190.7) < 0.1


def test_staircase_on_constant_slope():
    """Paper C §5.3: at slope 0.1 the flats are about 300 m and each climb about 139 m (+44 m)."""
    p = Params()
    u = np.arange(0, 2000.01, p.du)
    pr = solve_line(200 + 0.1 * u, p, 7.9)
    j = joints_of(pr["kinds"])
    pieces = [(pr["kinds"][a], (b - a) * p.du, pr["z"][b] - pr["z"][a]) for a, b in zip(j[:-1], j[1:])]
    climbs = [x for x in pieces if x[0] == "C"]
    flats = [x for x in pieces[1:-1] if x[0] == "F"]
    assert climbs and flats
    assert all(abs(c[1] - 139) < 6 and abs(c[2] - 44) < 2 for c in climbs)
    assert all(abs(f[1] - 300) < 8 for f in flats)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_floor_never_broken_and_fixed_rates(seed):
    p = Params()
    u = np.arange(0, 1500.01, p.du)
    g = 300 + np.cumsum(np.random.default_rng(seed).normal(0, 0.6, len(u)))
    g = gaussian_filter1d(g, 20)
    pr = solve_line(g, p, 7.9)
    assert (pr["z"] - g).min() >= p.hlo - 0.01
    slopes = np.round(np.diff(pr["z"]) / p.du, 3)
    assert set(np.unique(slopes)) <= {0.0, round(pr["gup"], 3), round(-pr["gdn"], 3)}


def test_ceiling_closing_bridges_only_narrow_pits():
    U = np.zeros(200)
    U[50:55] = -20      # 12.5 m pit: bridged
    U[100:140] = -20    # 100 m pit: kept
    c = close_ceiling(U, Params())
    assert c[50:55].max() == 0 and c[110:130].max() == -20


def test_dubins_reaches_goal():
    q0, q1 = (0, 0, 0.0), (50, 200, math.pi)
    L, w, tpq = dubins(q0, q1, 60)
    pts = dubins_sample(q0, 60, w, tpq, step=0.5)
    assert np.hypot(*(pts[-1] - np.array(q1[:2]))) < 1.0
    assert L >= math.hypot(50, 200)


# ------------------------------------------------------------ density: slopes facing away
def _slope_terrain(slope):
    """Ground rising to the east at `slope` (rise over run)."""
    x = np.arange(101) * 10.0
    return Terrain(np.tile(slope * x, (101, 1)), 0.0, 0.0, 10.0, 32636)


def test_slopes_facing_away_get_no_points():
    """Ground at x = 550 seen from x = 500, 100 m above. A 72° slope falling to the east turns
    its back to the scanner: abs() on the cosine used to credit it like a slope facing it."""
    p = Params()
    for slope, seen in ((-3.0, False), (0.0, True), (0.5, True)):
        T = _slope_terrain(slope)
        Q = np.array([[550.0, 500.0, 0.0]])
        Q[:, 2] = T.h(Q[:, 0], Q[:, 1])
        P3 = np.array([[500.0, 500.0, Q[0, 2] + 100.0]])
        got = point_density(T, P3, Q, 7.0, p)[0]
        n = np.array([-slope, 0, 1]) / math.hypot(slope, 1)
        R = math.hypot(50, 100)
        want = max(0.0, float(np.array([-50, 0, 100]) @ n) / R) * p.fp / (2 * p.alpha * 7.0 * R)
        assert got == pytest.approx(want, rel=1e-6)
        assert (got > 0) == seen


def test_line_density_ignores_slopes_facing_away():
    T = _slope_terrain(0.0)
    y = np.arange(300, 700, 2.5)
    cell = np.array([[550.0, 500.0, 0.0]])
    line = SimpleNamespace(xy=np.column_stack([np.full(len(y), 500.0), y]), z=np.full(len(y), 100.0))
    assert line_contrib(T, line, cell, Params())[1].sum() > 0
    # tilt only the normal, so that the facing test decides and not the shadow test
    T.normal = lambda x, y: np.tile([3.0, 0.0, 1.0], (len(x), 1)) / math.sqrt(10)
    assert line_contrib(T, line, cell, Params())[1].sum() == 0


# ------------------------------------------------------------ terrain from the opened DTM
@pytest.mark.parametrize("epsg", [32636, 4326, 2039, 3857])   # UTM, lon/lat, Israeli TM, web map
def test_terrain_from_any_crs(tmp_path, epsg):
    dtm = write_dtm(tmp_path / "d.tif", epsg)
    T = build_terrain(dtm, hexagon(epsg=epsg), margin=300, **quiet)
    assert T.epsg == 32636
    xy = np.random.default_rng(0).uniform(-500, 500, (200, 2))
    err = T.h(CX + xy[:, 0], CY + xy[:, 1]) - ground(xy[:, 0], xy[:, 1])
    assert np.abs(err).max() < 1.0
    sx, sy = T.to_src(CX + xy[:, 0], CY + xy[:, 1])
    bx, by = T.from_src(sx, sy)
    assert np.hypot(bx - CX - xy[:, 0], by - CY - xy[:, 1]).max() < 0.01
    assert not T.missing.any()


def test_dtm_without_crs(tmp_path):
    p = tmp_path / "d.tif"
    for geo in (True, False):
        write_dtm(p, 4326 if geo else 32636, with_crs=False)
        poly = hexagon(epsg=4326 if geo else 32636)
        if geo:
            assert build_terrain(str(p), poly, **quiet).epsg == 32636
        else:
            with pytest.raises(ValueError, match="no coordinate system"):
                build_terrain(str(p), poly, **quiet)


def test_polygon_without_dtm_data_is_refused(tmp_path):
    dtm = write_dtm(tmp_path / "d.tif", hole=(0, -200, 300, 200))
    with pytest.raises(ValueError, match="no data in"):
        run(hexagon(), dtm, **quiet)


def test_dtm_ending_near_the_polygon_is_flagged(tmp_path):
    dtm = write_dtm(tmp_path / "d.tif", half=300)
    P = run(hexagon(r=290), dtm, **quiet)
    assert any(f["rule"] == "terrain" and "guesses" in f["text"] for f in P.flags)


# ------------------------------------------------------------ a whole plan
@functools.lru_cache(maxsize=1)
def _plan():
    steps = []
    with tempfile.TemporaryDirectory() as d:
        dtm = write_dtm(os.path.join(d, "d.tif"), 2039)
        x, y = hexagon(epsg=2039)[3]
        P = run(hexagon(epsg=2039), dtm, Params(calm=0), home=(x - 200, y), progress=lambda f, s: steps.append(f), **quiet)
    return P, steps


def test_plan_altitudes_follow_paper_c():
    P, _ = _plan()
    p = P.p
    lines = [e for e in P.path if e["kind"] == "line"]
    assert len(lines) >= 3 and P.density["share"] > 0.95
    for e in lines:
        assert (e["z"] - P.T.h(e["xy"][:, 0], e["xy"][:, 1])).min() >= p.hlo - 0.01
        assert p.vmin <= e["v"] <= p.vmax
        # one steady speed; vertical speed only 0, +wup or -wdn. xy is resampled every du.
        vz = np.round(np.diff(e["z"]) / p.du * e["v"], 2)
        assert set(np.unique(vz)) <= {0.0, round(p.wup, 2), round(-p.wdn, 2)}


def test_plan_scans_fly_the_whole_path_in_order():
    P, _ = _plan()
    p = P.p
    assert len(P.scans) == P.split["count"] == len(P.sorties)
    n_lines = sum(e["kind"] == "line" for e in P.path)
    covered = {k: [] for k in range(n_lines)}
    last = -1
    for s in P.scans:
        assert 0 < s["time"] <= p.K + 1e-6
        for a, b in zip(s["pieces"], s["pieces"][1:]):         # pieces join up
            assert np.hypot(*(a["xy"][-1] - b["xy"][0])) < 2 * p.du + 0.5
        for q in s["pieces"]:
            if q["kind"] == "line":
                assert q["line"] >= last
                last = q["line"]
                covered[last].append((q["s0"], q["s1"]))
    for k, e in enumerate(x for x in P.path if x["kind"] == "line"):
        end = 0.0
        for s0, s1 in covered[k]:
            assert s0 <= end + 1e-6                            # no gap where a line is cut
            end = max(end, s1)
        assert end == pytest.approx(e["length"], abs=1e-6)


def test_progress_runs_from_0_to_1():
    _, steps = _plan()
    assert steps[0] == 0.0 and steps[-1] == 1.0 and steps == sorted(steps)


def test_no_home_means_no_sorties_and_cancel_stops(tmp_path):
    dtm = write_dtm(tmp_path / "d.tif")
    assert run(hexagon(r=250), dtm, **quiet).sorties == []
    calls = []

    def stop():
        calls.append(1)
        return len(calls) > 20
    with pytest.raises(Cancelled):
        run(hexagon(), dtm, cancelled=stop, **quiet)
    assert len(calls) == 21


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
