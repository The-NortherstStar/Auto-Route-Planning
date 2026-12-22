"""The density estimate of passes that climb, descend or bend (uploaded 3-D routes): checked
against pulses simulated one by one on flat ground, and numba against NumPy."""
import math
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_ROOT, os.path.join(_ROOT, 'src')]

import numpy as np                                          # noqa: E402
import pytest                                               # noqa: E402
import rasterio                                             # noqa: E402
from rasterio.transform import from_origin                  # noqa: E402

from density_estimate import _group_passes, estimate_density_grid     # noqa: E402
from dtm import DTM                                         # noqa: E402

try:
    from density_estimate_nb import estimate_density_grid_nb
except Exception:                                           # numba not installed
    estimate_density_grid_nb = None

KW = dict(pulse_freq_hz=300_000, scan_freq_hz=200, scan_half_angle_deg=50.0, speed_ms=6.0,
          min_points=50, is_geo=False)
N = 800


@pytest.fixture
def flat(tmp_path):
    p = str(tmp_path / 'd.tif')
    with rasterio.open(p, 'w', driver='GTiff', height=N, width=N, count=1, dtype='float32',
                       crs='EPSG:32636', transform=from_origin(0, N, 1, 1)) as d:
        d.write(np.zeros((N, N), 'float32'), 1)
    return DTM(p)


def wp(x, y, z, pid=1):
    return {'x': float(x), 'y': float(y), 'z': float(z), 'pass_id': pid}


def square(x, y, half=15):
    return [(x - half, y - half), (x + half, y - half), (x + half, y + half), (x - half, y + half), (x - half, y - half)]


def simulate(a, b, sq):
    """Points per m2 in the square from pulses fired along a -> b (nadir, fore and aft looks)."""
    rng = np.random.default_rng(3)
    a, b = np.array(a, float), np.array(b, float)
    length = math.hypot(*(b - a)[:2])
    n = int(KW['pulse_freq_hz'] * length / KW['speed_ms'])
    t, side = rng.uniform(0, 1, n), rng.uniform(-math.radians(50), math.radians(50), n)
    look = rng.integers(-1, 2, n)
    air = a + t[:, None] * (b - a)
    u = (b - a)[:2] / length
    d = air[:, 2] * np.tan(side)
    ahead = look * air[:, 2] * np.tan(np.radians(10 + 5 * np.abs(d) / (air[:, 2] * math.tan(math.radians(50)))))
    x = air[:, 0] + ahead * u[0] - d * u[1]
    y = air[:, 1] + ahead * u[1] + d * u[0]
    (x0, y0), (x1, y1) = sq[0], sq[2]
    return ((x > x0) & (x < x1) & (y > y0) & (y < y1)).sum() / ((x1 - x0) * (y1 - y0))


@pytest.mark.parametrize('at', [150, 400, 650])
@pytest.mark.parametrize('side', [0, 50])
def test_climbing_pass_matches_simulated_pulses(flat, at, side):
    """From 60 m to 140 m above ground: dense at the low end, thin at the high end."""
    a, b = (50, 400, 60), (750, 400, 140)
    sq = square(at, 400 + side)
    est = estimate_density_grid([wp(*a), wp(*b)], flat, sq, **KW)
    assert est['mean_density'] == pytest.approx(simulate(a, b, sq), rel=0.04)


def test_direction_does_not_matter(flat):
    a, b = wp(50, 400, 60), wp(750, 400, 140)
    one, two = (estimate_density_grid(r, flat, square(300, 430), **KW)['mean_density'] for r in ([a, b], [b, a]))
    assert one == pytest.approx(two, rel=1e-9)


def test_bent_pass_is_seen_leg_by_leg(flat):
    """A right-angle pass covers the ground under both legs, not the straight line between its
    ends, and equals the same two legs given as separate passes."""
    bent = [wp(100, 100, 100), wp(100, 600, 100), wp(600, 600, 100)]
    legs = [wp(100, 100, 100, 1), wp(100, 600, 100, 1), wp(100, 600, 100, 2), wp(600, 600, 100, 2)]
    for sq in (square(100, 300), square(350, 600)):
        got = estimate_density_grid(bent, flat, sq, **KW)
        assert got['mean_density'] > 50
        assert got['mean_density'] == estimate_density_grid(legs, flat, sq, **KW)['mean_density']


def test_points_on_a_straight_leg_change_nothing():
    even = [wp(0, 0, 100), wp(30, 0, 103), wp(60, 0, 106), wp(100, 0, 110)]
    assert _group_passes(even) == [[even[0], even[-1]]]
    kink = [wp(0, 0, 100), wp(50, 0, 100), wp(100, 0, 120)]
    assert len(_group_passes(kink)) == 2


@pytest.mark.skipif(estimate_density_grid_nb is None, reason='numba not installed')
def test_numba_matches_numpy_on_slopes_and_bends(tmp_path):
    yy, xx = np.mgrid[0:N, 0:N]
    p = str(tmp_path / 'd.tif')
    with rasterio.open(p, 'w', driver='GTiff', height=N, width=N, count=1, dtype='float32',
                       crs='EPSG:32636', transform=from_origin(0, N, 1, 1)) as d:
        d.write((100 + 0.1 * xx + 25 * np.sin(xx / 40.0) * np.cos(yy / 55.0)).astype('float32'), 1)
    route = [wp(100, 100, 230), wp(120, 500, 290), wp(500, 650, 250), wp(300, 80, 260, 2), wp(320, 700, 200, 2)]
    region = square(330, 380, 200)
    a, b = estimate_density_grid(route, DTM(p), region, **KW), estimate_density_grid_nb(route, DTM(p), region, **KW)
    for k in ('n_fail', 'n_cells', 'n_thin', 'n_shadow', 'n_gap', 'n_backface', 'median_density', 'min_density'):
        assert a[k] == b[k], k
    # same sums, but NumPy adds piece by piece and numba look by look: equal to rounding
    assert np.allclose(a['in_region_density'], b['in_region_density'], rtol=1e-12, atol=0)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
