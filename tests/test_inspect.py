"""The explanation of a single ground cell agrees with the plan's own density."""
import math
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_ROOT, os.path.join(_ROOT, 'tests')]

import numpy as np                                          # noqa: E402
import pytest                                               # noqa: E402

from lidarplan import edit                                  # noqa: E402
from lidarplan.inspect import cell_at, explain              # noqa: E402
from lidarplan.params import Params                         # noqa: E402
from lidarplan.pipeline import run                          # noqa: E402
from lidarplan_site import hexagon, write_dtm               # noqa: E402


@pytest.fixture(scope='module')
def plan(tmp_path_factory):
    dtm = write_dtm(tmp_path_factory.mktemp('d') / 'd.tif')
    return run(hexagon(r=400), dtm, Params(), log=lambda m: None)


def test_every_cell_is_found_at_its_own_place(plan):
    P, s = plan, plan.p.dens_cell
    for i in range(0, len(P.cells), 97):
        x, y = P.cells[i, :2]
        assert cell_at(P, x, y) == i
        assert cell_at(P, x + 0.45 * s, y - 0.45 * s) == i
    x0, y0, _, _ = P.poly.bounds
    assert cell_at(P, x0 - 50, y0 - 50) is None
    assert cell_at(P, x0 + 1, y0 + 1) is None                   # in the box, outside the hexagon


def test_the_lines_add_up_to_the_density_of_the_plan(plan):
    P = plan
    for i in range(0, len(P.cells), 41):
        e = explain(P, i)
        assert sum(q['density'] for q in e['lines']) == pytest.approx(P.density['rho'][i], rel=1e-9, abs=1e-9)
        assert e['density'] == P.density['rho'][i]
        assert all((q['density'] > 0) == (q['why'] is None) for q in e['lines'])
        for q in e['lines']:
            if q['why'] is None:
                assert q['range'] <= P.p.rmax and q['scan_angle'] <= P.p.fov_deg / 2 + 1e-3
                assert q['scans'] and math.dist(q['source'], (*e['xy'], e['ground'])) == pytest.approx(q['range'])
        assert bool(e['reason']) == (e['density'] < e['target'])


def test_a_slower_line_reaches_the_target_as_promised(plan):
    P = edit.set_speed(plan, 0, 10.0)
    hits = 0
    for i in np.flatnonzero(P.density['rho'] < P.p.rho)[::7]:
        e = explain(P, int(i))
        if 'would reach the target' in e['reason']:
            best = e['lines'][0]
            v = float(e['reason'].split(' at ')[-1].split(' m/s')[0])
            total = e['density'] - best['density'] + best['density'] * best['speed'] / v
            assert P.p.vmin <= v < best['speed'] and total >= e['target'] - 1e-6
            hits += 1
    assert hits


def test_ground_no_line_sees_is_explained(plan):
    P = edit.delete(plan, [0])                                  # leaves a strip without its line
    dark = np.flatnonzero(P.density['rho'] == 0)
    assert len(dark)
    for i in dark[:: max(1, len(dark) // 20)]:
        assert explain(P, int(i))['reason'].startswith('No line')
