"""Write a Paper C plan as HELIOS++ surveys, one per scan, over one shared terrain mesh.

Lines that curve and change altitude become many short legs: HELIOS++ flies straight between
legs, so the legs follow the line to within TOL_M. Each leg carries its own speed along the
slope, so that the horizontal speed stays the line's. The scanner is on along lines only.
All coordinates are metres from an origin that is written to origin.json.
"""
import json
import math
import os

import numpy as np

from helios_config import DEFAULT_PLATFORM_REF, DEFAULT_SCANNER_REF
from helios_integration import _write_scene_xml, build_survey_xml, export_trajectory
from lidarplan.terrain import build_terrain
from lidarplan.transit import rdp
from scanner import scan_lines_for_square_pattern

TOL_M = 0.2


def scan_route(P, scan, origin):
    """Waypoints {x, y, z, speed, pass_id} of one scan, metres from origin. speed is along the
    path to the next waypoint; pass_id is None in turns (scanner off)."""
    out = []
    for q in scan['pieces']:
        pts = np.column_stack([q['xy'], q['z']])
        pts = pts[rdp(pts, TOL_M)]
        seg = np.diff(pts, axis=0)
        flat = np.hypot(seg[:, 0], seg[:, 1])
        long = np.linalg.norm(seg, axis=1)
        if q['kind'] == 'line':
            speed = q['v'] * long / np.maximum(flat, 1e-9)
        else:
            turn = next(e for e in P.path if e['kind'] == 'turn' and e['after'] == q['after'])
            speed = np.full(len(seg), long.sum() / turn['time'])
        for k, (x, y, z) in enumerate(pts):
            out.append({'x': x - origin[0], 'y': y - origin[1], 'z': z,
                        'speed': round(float(speed[min(k, len(speed) - 1)]), 4),
                        'pass_id': q['line'] if q['kind'] == 'line' else None})
    return out


def write_mesh(T, path, origin):
    """The terrain grid as a Wavefront OBJ, two triangles per cell."""
    X, Y = np.meshgrid(T.x0 + np.arange(T.nx) * T.res - origin[0], T.y0 + np.arange(T.ny) * T.res - origin[1])
    i = np.arange(T.nx * T.ny).reshape(T.ny, T.nx) + 1
    a, b, c, d = (q.ravel() for q in (i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]))
    with open(path, 'w', encoding='ascii') as f:
        np.savetxt(f, np.column_stack([X.ravel(), Y.ravel(), T.z.ravel()]), 'v %.3f %.3f %.3f')
        np.savetxt(f, np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])]), 'f %d %d %d')


def export_surveys(P, folder, mesh_m=5.0, log=lambda m: None):
    """Write terrain.obj, scene.xml, origin.json and scan_NN/{survey.xml, trajectory.txt} into
    `folder`. Returns the survey files."""
    os.makedirs(folder, exist_ok=True)
    ring = np.array(P.poly.exterior.coords)
    x, y = P.T.to_src(ring[:, 0], ring[:, 1])
    log('Building the terrain mesh…')
    T = build_terrain(P.T.path, list(zip(x, y)), res=mesh_m, margin=500.0, log=log, epsg=P.T.epsg)
    origin = [round(0.5 * (T.extent[0] + T.extent[2])), round(0.5 * (T.extent[1] + T.extent[3]))]
    obj, scene = os.path.join(folder, 'terrain.obj'), os.path.join(folder, 'scene.xml')
    write_mesh(T, obj, origin)
    _write_scene_xml(obj, scene)
    with open(os.path.join(folder, 'origin.json'), 'w', encoding='utf-8') as f:
        json.dump({'crs': f'EPSG:{T.epsg}', 'x': origin[0], 'y': origin[1], 'mesh_m': mesh_m}, f, indent=1)
    p, files = P.p, []
    half = p.fov_deg / 2
    for s in P.scans:
        route = scan_route(P, s, origin)
        sub = os.path.join(folder, f"scan_{s['index']:02d}")
        os.makedirs(sub, exist_ok=True)
        v = min(q['v'] for q in s['pieces'] if q['kind'] == 'line')
        export_trajectory(route, os.path.join(sub, 'trajectory.txt'), v, is_geo=False)
        files.append(build_survey_xml(
            route, scene, os.path.join(sub, 'survey.xml'), speed_ms=v, pulse_freq_hz=int(p.fp),
            scan_freq_hz=round(scan_lines_for_square_pattern(p.fp, p.h0, half, v), 1),
            scan_angle_deg=half, scanner_ref=DEFAULT_SCANNER_REF, platform_ref=DEFAULT_PLATFORM_REF,
            survey_name=f"scan_{s['index']:02d}"))
        log(f"Scan {s['index']}: {len(route)} legs")
    assert all(math.isfinite(w['speed']) for w in route)
    return files
