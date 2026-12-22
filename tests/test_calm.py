"""The calm lift: least change of vertical speed within a band around the desired height, with a
limit on vertical acceleration, and the scan fan inside the first MTA zone."""
import math
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_ROOT, os.path.join(_ROOT, 'tests')]

import numpy as np                                                          # noqa: E402
import pytest                                                               # noqa: E402
from scipy.ndimage import gaussian_filter1d                                 # noqa: E402
from types import SimpleNamespace                                           # noqa: E402

from lidarplan import calm                                                  # noqa: E402
from lidarplan.density import reprofile_slowed                              # noqa: E402
from lidarplan.lines import make_line, normals_left                         # noqa: E402
from lidarplan.params import Params, problems                               # noqa: E402
from lidarplan.pipeline import run                                          # noqa: E402
from lidarplan.profile import solve_line                                    # noqa: E402
from lidarplan.terrain import Terrain                                       # noqa: E402
from lidarplan_site import hexagon, write_dtm                               # noqa: E402
from shapely.geometry import box                                            # noqa: E402

P = Params().effective()


def rough(seed, n=801, size=1.2):
    g = 300 + np.cumsum(np.random.default_rng(seed).normal(0, size, n))
    return gaussian_filter1d(g, 20)


def test_band_comes_from_the_desired_height():
    p = Params(h=80, htol=0.25).effective()
    assert (p.hlo, p.hhi) == (60, 100)
    assert Params(calm=0).effective() == Params(calm=0)
    assert calm.mta_range(Params(mta_margin=0)) == pytest.approx(249.75, abs=0.01)       # c / 2 / 600 kHz
    assert P.rmax == pytest.approx(calm.mta_range(P))


def test_even_ground_and_small_bumps_need_no_change_at_all():
    u = np.arange(801) * P.du
    for g in (np.full(801, 200.0), 200 + 0.1 * u, 200 + 0.1 * u + 20 * np.sin(u / 90)):
        pr = calm.profile(g, P, 8.0)
        assert pr['changes'] == 0 and pr['vz_total'] < 0.02 and pr['az_max'] < 0.01
        assert pr['agl_min'] >= P.hlo and pr['agl_max'] <= P.hhi


@pytest.mark.parametrize('seed', range(5))
def test_limits_hold_and_it_is_far_calmer_than_paper_c(seed):
    g = rough(seed)
    pr = calm.profile(g, P, 7.0)
    vz, a = calm.figures(pr['z'], 7.0, P.du)
    assert (pr['z'] - g).min() >= P.hlo                                   # the floor, everywhere
    assert np.abs(a).max() <= P.azmax * 1.01
    assert -P.wdn - 1e-6 <= vz.min() and vz.max() <= P.wup + 1e-6
    # vertical speed is continuous: no step bigger than the acceleration allows
    assert np.abs(np.diff(vz)).max() <= P.azmax * P.du / 7.0 * 1.01
    old = solve_line(g, Params(), 7.0)
    _, before = calm.changes(old['z'], 7.0, P.du)
    assert pr['vz_total'] < 0.5 * before


def test_no_other_profile_changes_vertical_speed_less():
    """A hill that no straight profile clears within the band: against a brute-force search over
    profiles with one bend, which are allowed to bend at once."""
    u = np.arange(401) * P.du
    g = 200 + 90 * np.exp(-((u - 500) / 170) ** 2)
    p = Params(azmax=3.0).effective()
    pr = calm.profile(g, p, 7.0)
    assert pr['agl_max'] <= p.hhi + 0.6
    best = np.inf
    for a in np.arange(270, 332, 4.0):
        for b in np.arange(355, 422, 4.0):
            for c in np.arange(270, 332, 4.0):
                for m in np.arange(350, 660, 50.0):
                    z = np.interp(u, [0, m, 1000], [a, b, c])
                    if (z >= g + p.hlo).all() and (z <= g + p.hhi).all():
                        best = min(best, 7.0 * abs((c - b) / (1000 - m) - (b - a) / m))
    assert np.isfinite(best) and pr['vz_total'] <= best * 1.1


def test_ground_too_steep_is_flagged_and_the_floor_still_holds():
    u = np.arange(401) * P.du
    g = 200 + 250 / (1 + np.exp(-(u - 500) / 30))
    pr = calm.profile(g, P, 8.0)
    assert (pr['z'] - g).min() >= P.hlo and pr['v'] == P.vmin
    assert [f['rule'] for f in pr['flags']] == ['R4'] and pr['agl_max'] > P.hhi
    assert pr['az_max'] <= P.azmax * 1.01


def _slope(k):
    x = np.arange(161) * 10.0
    return Terrain(np.tile(400 + k * (x - 800), (161, 1)), 0.0, 0.0, 10.0, 32636)


def _farthest(T, x, y, z, p):
    """Longest range of any beam of a fan across an eastward-sloping site, by ray casting."""
    r = np.arange(5, 900, 0.5)
    out = 0
    for a in np.linspace(-p.alpha, p.alpha, 201):
        hit = z - np.cos(a) * r <= T.h(x + np.sin(a) * r, np.full(len(r), y))
        out = max(out, r[hit.argmax()] if hit.any() else np.inf)
    return out


@pytest.mark.parametrize('k', [0.0, 0.2, -0.35])
def test_mta_ceiling_is_where_the_first_beam_gets_too_long(k):
    T = _slope(k)
    y = np.arange(400, 1200, 2.5)
    xy = np.column_stack([np.full(len(y), 800.0), y])
    cap = calm.mta_ceiling(T, xy, normals_left(xy), T.h(xy[:, 0], xy[:, 1]), P)
    R = calm.mta_range(P)
    z = float(cap[100])
    assert _farthest(T, 800.0, 800.0, z - 2.5, P) <= R + 1
    assert _farthest(T, 800.0, 800.0, z + 2.5, P) > R - 1
    if k == 0:
        assert z - 400 == pytest.approx(R * math.cos(P.alpha), abs=2.5)


def test_line_stays_under_the_mta_ceiling_and_the_share_is_counted():
    """Along a slope of 20 %, 130 m above ground would be too high for the outer beams."""
    T = _slope(0.2)
    y = np.arange(300, 1300, 2.5)
    xy = np.column_stack([np.full(len(y), 800.0), y])
    L = make_line(T, xy, box(700, 350, 900, 1250), P, 7.0)
    assert L.cap.max() < L.g.max() + P.hhi and (L.z <= L.cap + 0.1).all()
    assert calm.mta_share(T, [L], P)[0] == 0
    high = SimpleNamespace(xy=L.xy, nrm=L.nrm, inP=L.inP, z=L.g + 150, _mta=None)
    assert 0.02 < calm.mta_share(T, [high], P)[0] < 0.2


def test_impossible_pulse_rate_is_refused_with_the_reason():
    assert problems(Params()) == []
    assert 'MTA zone' in problems(Params(fp=1_200_000))[0]
    assert problems(Params(fp=1_200_000, mta=0)) == []


def test_a_slower_line_keeps_its_altitudes_and_so_does_the_way_back():
    T = _slope(0.1)
    x = np.arange(200, 1300, 2.5)
    L = make_line(T, np.column_stack([x, np.full(len(x), 800.0)]), box(250, 700, 1250, 900), P, 8.0)
    z = L.z.copy()
    back = L.profile(1, P)
    assert np.allclose(back['z'][::-1], z)
    reprofile_slowed(T, [L], [7.0], P, log=lambda m: None)
    assert L.prof['v'] == 7.0 and np.array_equal(L.z, z)


def test_whole_plan(tmp_path):
    dtm = write_dtm(tmp_path / 'd.tif')
    new, old = (run(hexagon(), dtm, Params(calm=c), log=lambda m: None) for c in (1, 0))
    p = new.p

    def total(R):
        return sum(calm.changes(L.z, L.prof['v'], p.du)[1] for L in R.flown)
    assert total(new) < 0.35 * total(old)
    for L in new.flown:
        assert (L.z - L.g).min() >= p.hlo - 0.01
        assert np.abs(calm.figures(L.z, L.prof['v'], p.du)[1]).max() <= p.azmax * 1.02
    assert new.density['share'] > 0.97 and old.mta is None
    assert new.mta['share'] <= calm.mta_share(new.T, [SimpleNamespace(
        xy=L.xy, nrm=L.nrm, inP=L.inP, z=L.z, _mta=None) for L in old.flown], p).mean() + 0.005


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
