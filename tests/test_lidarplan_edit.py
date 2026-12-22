"""Figures per scan and line, editing lines of a finished plan, terrain split, side valleys, and
the files written from a plan."""
import io
import json
import math
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_ROOT, os.path.join(_ROOT, 'src'), os.path.join(_ROOT, 'tests')]

import numpy as np                                                          # noqa: E402
import pytest                                                               # noqa: E402
from shapely import contains_xy                                             # noqa: E402
from types import SimpleNamespace                                           # noqa: E402

from helios_export import export_surveys, scan_route                        # noqa: E402
from lidarplan import edit                                                  # noqa: E402
from lidarplan.calm import figures                                          # noqa: E402
from lidarplan.density import line_contrib                                  # noqa: E402
from lidarplan.export import build_zip, kml                                 # noqa: E402
from lidarplan.lines import curvature, resample                             # noqa: E402
from lidarplan.metrics import describe, part_density, stretches             # noqa: E402
from lidarplan.params import Params                                         # noqa: E402
from lidarplan.pipeline import run, with_home                               # noqa: E402
from lidarplan.regions import label_cells, split_polygon                    # noqa: E402
from lidarplan.terrain import Terrain, build_terrain                        # noqa: E402
from lidarplan_site import (CX, CY, box_around, gully, hexagon, two_slopes,  # noqa: E402
                            write_dtm, write_grid)

quiet = dict(log=lambda m: None)


@pytest.fixture(scope='module')
def folder():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        yield d


@pytest.fixture(scope='module', params=[1, 0], ids=['calm', 'paper-c'])
def plan(folder, request):
    return run(hexagon(), write_dtm(os.path.join(folder, 'd.tif')), Params(calm=request.param), **quiet)


# ------------------------------------------------------------ density of curved, climbing lines
@pytest.mark.parametrize('climb', [0.0, 0.05])
def test_density_in_a_bend_matches_simulated_pulses(climb):
    """A left turn of 250 m radius over flat ground, pulse by pulse against the model."""
    p = Params()
    rng = np.random.default_rng(1)
    T = Terrain(np.zeros((200, 200)), -1000., -1000., 10., 32636)
    r0, v = 250.0, 7.0
    a = np.radians(np.arange(-90, 90, 0.1))
    xy = resample(np.column_stack([r0 * np.cos(a), r0 * np.sin(a)]), p.du)
    s = np.arange(len(xy)) * p.du
    z = 95 + climb * s
    n = int(p.fp * s[-1] / v)
    u, th = rng.uniform(0, s[-1], n), rng.uniform(-p.alpha, p.alpha, n)
    ang, r = u / r0 - math.pi / 2, r0 - np.interp(u, s, z) * np.tan(th)
    for left in (-90, -40, 0, 40, 90):
        rr = r0 - left
        hits = ((np.abs(r - rr) < 4) & (np.abs(ang) < 0.12)).sum() / (0.24 * rr * 8)
        q = np.linspace(-0.12, 0.12, 41)
        cells = np.column_stack([rr * np.cos(q), rr * np.sin(q), 0 * q])
        _, val = line_contrib(T, SimpleNamespace(xy=xy, z=z), cells, p)
        assert val.mean() / v == pytest.approx(hits, rel=0.03)


# ------------------------------------------------------------ figures per part
def test_parts_add_up_to_the_plan(plan):
    P = plan
    d = [describe(P, s) for s in P.scans]
    for s, m in zip(P.scans, d):
        assert m['time'] == pytest.approx(s['time'])
        assert P.p.hlo - 0.01 <= m['agl'][0] <= m['agl'][1] <= m['agl'][2]
        assert m['level'] + m['climb'] + m['descent'] == pytest.approx(1)
        assert 0 <= m['share_alone'] <= m['share_all'] <= 1
        dist, g, z, on = m['profile']
        assert np.all(np.diff(dist) >= 0) and (z - g)[on].min() == pytest.approx(m['agl'][0])
    # every line once, whole: its parts' density is the plan's density
    rho = np.zeros(len(P.cells))
    for k, L in enumerate(P.flown):
        i, own = part_density(P, [(k, 0, len(L.s) - 1)])
        rho[i] += own
    assert np.allclose(rho, P.density['rho'])


def test_a_line_and_its_scan_have_their_own_figures(plan):
    P = plan
    s = next(s for s in P.scans if len(stretches(s)) >= 2)
    j = next(j for j, q in enumerate(s['pieces']) if q['kind'] == 'line')
    q = s['pieces'][j]
    one, whole = describe(P, s, [q]), describe(P, s)
    assert one['lines'] == [q['line'] + 1] and len(whole['lines']) >= 2
    assert one['time'] == pytest.approx((q['s1'] - q['s0']) / q['v'], rel=0.02)
    assert one['speed'] == (q['v'], q['v']) and one['length'] < whole['length'] and one['area'] < whole['area']
    assert whole['overlap'] is not None and 0 < whole['overlap'] < 1
    for _, other, dist, share in one['overlaps']:
        assert abs(other - q['line']) == 1 and len(dist) == len(share)


# ------------------------------------------------------------ editing
def _rules_hold(P):
    p = P.p
    for e in P.path:
        if e['kind'] != 'line':
            continue
        assert (e['z'] - P.T.h(e['xy'][:, 0], e['xy'][:, 1])).min() >= p.hlo - 0.01
        step = np.hypot(*np.diff(e['xy'], axis=0).T)
        assert step.max() < p.du + 0.05
        vz = np.diff(e['z']) / p.du * e['v']
        if p.calm:
            assert -p.wdn - 0.01 <= vz.min() and vz.max() <= p.wup + 0.01
            assert np.abs(figures(e['z'], e['v'], p.du)[1]).max() <= p.azmax * 1.02
        else:
            assert set(np.unique(np.round(vz, 2))) <= {0.0, round(p.wup, 2), round(-p.wdn, 2)}
    assert sum(1 for e in P.path if e['kind'] == 'line') == len(P.lines) == len(P.flown)
    assert max(s['time'] for s in P.scans) <= p.K + 1e-6


def test_bend_moves_the_line_and_keeps_the_rules(plan):
    k = 1
    L = plan.lines[k]
    i = len(L.xy) // 2
    Q = edit.bend(plan, k, i, (0, 40))
    M = Q.lines[k]
    near = np.hypot(*(M.xy - (L.xy[i] + (0, 40))).T).min()
    assert near < 12                                       # it now passes (almost) where it was dragged
    assert np.hypot(*(M.xy[0] - L.xy[0])) < 5 and np.hypot(*(M.xy[-1] - L.xy[-1])) < 5
    assert np.abs(curvature(resample(M.xy, 5.0))[3:-3]).max() < 1.3 / Q.p.rmin
    _rules_hold(Q)
    assert not np.array_equal(Q.density['rho'], plan.density['rho'])
    # the old plan is untouched and the other lines are shared, not solved again
    assert plan.lines[k] is L and all(a is b for j, (a, b) in enumerate(zip(plan.lines, Q.lines)) if j != k)


def test_ends_shorten_and_lengthen(plan):
    L = plan.lines[1]
    longer = edit.move_end(plan, 1, 1, L.xy[-1] + (L.xy[-1] - L.xy[-41]))
    shorter = edit.move_end(plan, 1, 0, L.xy[80])
    assert longer.lines[1].length == pytest.approx(L.length + 100, abs=6)
    assert np.allclose(longer.lines[1].xy[0], L.xy[0])
    assert shorter.lines[1].length == pytest.approx(L.length - 200, abs=6)
    assert np.allclose(shorter.lines[1].xy[-1], L.xy[-1])
    for Q in (longer, shorter):
        _rules_hold(Q)


def test_speed_and_height(plan):
    Q = edit.set_speed(plan, 0, 7.0)
    assert Q.lines[0].prof['v'] == 7.0
    _rules_hold(Q)
    R = edit.set_lift(Q, 0, 20)
    assert (R.lines[0].z - R.lines[0].g).min() >= R.p.hlo + 20 - 0.01 and R.lines[0].prof['v'] == 7.0
    _rules_hold(R)
    back = edit.set_lift(R, 0, 0)
    assert np.allclose(back.lines[0].z, Q.lines[0].z)
    with pytest.raises(ValueError, match='AGL floor'):
        edit.set_lift(plan, 0, -5)
    with pytest.raises(ValueError, match='between'):
        edit.set_speed(plan, 0, 30)


def test_delete_and_add(plan):
    Q = edit.delete(plan, [1])
    assert len(Q.lines) == len(plan.lines) - 1 and Q.density['share'] < plan.density['share']
    L = plan.lines[1]
    R = edit.add(Q, [L.xy[0], L.xy[len(L.xy) // 2], L.xy[-1]])
    assert len(R.lines) == len(plan.lines) and R.density['share'] > Q.density['share']
    _rules_hold(R)
    with pytest.raises(ValueError, match='at least'):
        edit.add(plan, [L.xy[0], L.xy[3]])
    with pytest.raises(ValueError, match='terrain'):
        edit.add(plan, [L.xy[0], L.xy[0] + 9000])


# ------------------------------------------------------------ terrain split
def test_labels_are_the_best_possible():
    """On a grid small enough to try everything, no labelling beats the one found."""
    rng = np.random.default_rng(5)
    for border in (0.1, 0.5, 2.0):
        cost = rng.uniform(0, 1, (9, 2))
        inside = np.ones((3, 3), bool)
        lab = label_cells(cost, inside, border)

        def energy(g):
            return cost[np.arange(9), g.ravel()].sum() + border * ((g[1:] != g[:-1]).sum() + (g[:, 1:] != g[:, :-1]).sum())
        best = min(energy(np.array([(m >> b) & 1 for b in range(9)]).reshape(3, 3)) for m in range(512))
        assert energy(lab) == pytest.approx(best, abs=0.02)


def test_split_follows_the_terrain(folder):
    dtm = write_grid(os.path.join(folder, 'two.tif'), two_slopes)
    poly = box_around(700, 400)
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    T = build_terrain(dtm, poly, **quiet)
    parts = split_polygon(T, Polygon(poly), Params(), **quiet)
    assert len(parts) == 2
    west, east = sorted(parts, key=lambda g: g.centroid.x)
    x, y = np.random.default_rng(2).uniform(-1, 1, (2, 2000)) * [[700], [400]]
    clear = np.abs(x + y) > 150                            # not right beside the ridge
    assert (contains_xy(east, CX + x, CY + y) == (x > -y))[clear].mean() > 0.97
    assert Polygon(poly).difference(unary_union(parts)).area < 1
    same = build_terrain(write_grid(os.path.join(folder, 'one.tif'), lambda x, y: 500 + 0.5 * y), poly, **quiet)
    assert len(split_polygon(same, Polygon(poly), Params(), **quiet)) == 1


def test_plan_with_regions(folder):
    dtm = write_grid(os.path.join(folder, 'two2.tif'), two_slopes)
    P = run(box_around(700, 400), dtm, Params(regions=1), **quiet)
    assert len(P.regions) == 2
    # no strip stays without any points, and away from the polygon's edge the target is met,
    # also along the border between the regions
    assert (P.density['rho'] == 0).mean() < 0.002
    deep = contains_xy(P.poly.buffer(-150), P.cells[:, 0], P.cells[:, 1])
    assert (P.density["rho"][deep] >= P.p.rho).mean() > 0.97

    def heading(L):
        d = L.xy[-1] - L.xy[0]
        return abs(d[0]) > abs(d[1])                       # True: runs east-west
    for r, g in enumerate(P.regions):
        want = g.centroid.x < CX                           # the west part's contours run east-west
        assert [heading(L) for L in P.lines if L.region == r].count(want) >= sum(L.region == r for L in P.lines) - 1
    order = [L.region for L in P.lines]
    assert order == sorted(order) or order == sorted(order, reverse=True)      # one region after the other
    _rules_hold(P)


# ------------------------------------------------------------ side valleys
def test_side_valley_gets_its_own_line(folder):
    dtm = write_grid(os.path.join(folder, 'gully.tif'), gully)
    poly = box_around(450, 450)
    plain, P = run(poly, dtm, Params(calm=0), **quiet), run(poly, dtm, Params(calm=0, corridors=1), **quiet)
    assert not any(L.valley for L in plain.lines)
    valley = [L for L in P.lines if L.valley]
    assert len(valley) == 1 and len(P.lines) == len(plain.lines) + 1
    assert np.abs(valley[0].xy[:, 0] - CX).max() < 40 and valley[0].length > 500       # down the gully
    inside = np.abs(P.cells[:, 0] - CX) < 40

    def lowest(Q):                                         # least height above the gully floor's cells
        out = np.full(len(Q.cells), np.inf)
        for L in Q.flown:
            i, _, j = line_contrib(Q.T, L, Q.cells, Q.p, with_sample=True)
            out[i] = np.minimum(out[i], L.z[j] - Q.cells[i, 2])
        return out[inside]
    assert np.mean(lowest(P) > 125) < 0.5 * np.mean(lowest(plain) > 125)
    assert P.density['share'] >= plain.density['share'] - 0.005
    _rules_hold(P)


# ------------------------------------------------------------ files
def test_flight_files(plan):
    home = tuple(np.array(hexagon()[3]) - (150, 0))
    with pytest.raises(ValueError, match='home point'):
        build_zip(plan)
    P = with_home(plan, home)
    z = zipfile.ZipFile(io.BytesIO(build_zip(P)))
    n = len(P.scans)
    assert sorted(z.namelist()) == sorted(['params.json', 'plan.kml']
                                          + [f'scan_{i + 1:02d}.{e}' for i in range(n) for e in ('json', 'plan')])
    assert Params.from_dict(json.loads(z.read('params.json'))) == P.p
    ET.fromstring(z.read('plan.kml'))
    ET.fromstring(kml(plan))                                # the KML works without a home point too
    hlon, hlat = P.T.to_lonlat(*P.home)
    for i, s in enumerate(P.sorties):
        m = json.loads(z.read(f'scan_{i + 1:02d}.json'))
        scan = [w for w in m['waypoints'] if w['type'] == 'scan']
        assert min(w['agl'] for w in scan) >= P.p.hlo - 0.5
        assert {w['line'] for w in scan} == {q['line'] + 1 for q in P.scans[i]['pieces'] if q['kind'] == 'line'}
        items = json.loads(z.read(f'scan_{i + 1:02d}.plan'))['mission']['items']
        assert items[0]['command'] == 22 and items[-1]['command'] == 21                # take-off … land
        assert items[-1]['params'][4:6] == pytest.approx([hlat, hlon])
        assert [w['doJumpId'] for w in items] == list(range(1, len(items) + 1))
        # following the file at its speeds takes the time that was planned for the scan
        t, v, at, on = 0.0, None, None, False
        for w in items:
            if w['command'] == 178:
                v = w['params'][1]
            elif w['command'] == 16:
                x, y = P.T.to_xy(w['params'][5], w['params'][4])
                if at is not None and v <= P.p.vmax and on:
                    t += math.hypot(x - at[0], y - at[1]) / v
                at, on = (x, y), v <= P.p.vmax
        assert t == pytest.approx(s['times']['scan'], rel=0.12)


def test_moving_home_keeps_lines_and_reaches_off_the_grid(plan):
    P = with_home(plan, (CX - 1500, CY))
    assert P.lines is plan.lines and len(P.sorties) == len(plan.scans) and plan.sorties == []
    assert P.T.inside(*P.home) and min(w['agl'] for s in P.sorties for w in s['waypoints']
                                       if w['type'] == 'transit') >= P.p.transit_clear - 1
    assert with_home(P, None).sorties == []


def test_helios_surveys(plan, folder):
    out = os.path.join(folder, 'helios')
    files = export_surveys(plan, out, mesh_m=20)
    assert len(files) == len(plan.scans)
    origin = json.load(open(os.path.join(out, 'origin.json')))
    half = 0
    for f, s in zip(files, plan.scans):
        legs = ET.parse(f).getroot().findall('survey/leg')
        ps = [leg.find('platformSettings').attrib for leg in legs]
        xyz = np.array([[float(a[k]) for k in 'xyz'] for a in ps])
        on = [leg.find('scannerSettings').get('active') == 'true' for leg in legs]
        # legs follow the curved, climbing lines
        for q in s['pieces']:
            want = np.column_stack([q['xy'] - (origin['x'], origin['y']), q['z']])
            for p0 in want[::20]:
                a, b = xyz[:-1], xyz[1:]
                t = np.clip(((p0 - a) * (b - a)).sum(1) / np.maximum(((b - a) ** 2).sum(1), 1e-9), 0, 1)
                assert np.linalg.norm(a + t[:, None] * (b - a) - p0, axis=1).min() < 0.3
        # flying them takes the scan's time, with the scanner on only along the lines
        d = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        v = np.array([float(a['movePerSec_m']) for a in ps])[:-1]
        assert (d / v).sum() == pytest.approx(s['time'], rel=0.03)
        lines = sum((q['s1'] - q['s0']) / q['v'] for q in s['pieces'] if q['kind'] == 'line')
        assert (d / v)[np.array(on[:-1])].sum() == pytest.approx(lines, rel=0.03)
        half += len(legs)
    assert half > 2 * len(plan.lines)                       # bends and climbs were not collapsed
    # the mesh is the terrain, in the same frame
    V = np.array([[float(c) for c in ln.split()[1:]] for ln in open(os.path.join(out, 'terrain.obj')) if ln[0] == 'v'])
    pick = V[::97]
    assert np.abs(plan.T.h(pick[:, 0] + origin['x'], pick[:, 1] + origin['y']) - pick[:, 2])[
        plan.T.inside(pick[:, 0] + origin['x'], pick[:, 1] + origin['y'], margin=20)].max() < 4
    assert scan_route(plan, plan.scans[0], (0, 0))[0]['pass_id'] == 0


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
