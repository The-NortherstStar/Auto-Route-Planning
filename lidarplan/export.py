"""Flight files: per scan a neutral JSON and a QGroundControl .plan, plus one KML, in a zip.
They need a home point (P.home); the KML alone does not."""
import io
import json
import zipfile
from datetime import datetime

import numpy as np

from .missions import describe_cut, path_lines


def _f(x, n=2):
    return None if x is None else round(float(x), n)


def mission_json(P, s):
    T, p = P.T, P.p
    L = path_lines(P.path)
    wps = []
    for w in s["waypoints"]:
        lon, lat = T.to_lonlat(w["x"], w["y"])
        d = dict(lat=round(lat, 7), lon=round(lon, 7), alt_amsl=_f(w["z"]), agl=_f(w["agl"]), type=w["type"])
        for k in ("line", "speed", "piece", "s"):
            if k in w:
                d[k] = w[k] if not isinstance(w[k], float) else _f(w[k])
        wps.append(d)
    m = s["mission"]
    hl = T.to_lonlat(*s["home"])
    return dict(
        schema="lidarplan.mission/1",
        created=datetime.now().isoformat(timespec="seconds"),
        method="Paper C (lidar_plan_engineering.pdf): contour lines, fixed-rate profiles, running-movie missions",
        crs="EPSG:4326 (lat/lon)", altitude="metres in the DTM's own height system; agl = above the DTM directly below",
        terrain=dict(source=T.source, grid_m=T.res),
        vehicle=dict(type="multirotor", climb_rate=p.wup, descent_rate=p.wdn, turn_radius=p.rt,
                     transit_speed=p.transit_speed),
        sensor=dict(prr_hz=p.fp, fov_deg=p.fov_deg, density_target=p.rho),
        home=dict(lat=round(hl[1], 7), lon=round(hl[0], 7), ground_amsl=_f(s["z_home"]), takeoff_climb=p.takeoff_climb),
        mission=dict(index=s["index"], of=len(P.sorties), start=describe_cut(m["start_cut"], L),
                     end=describe_cut(m["end_cut"], L, end=True), cut_overlap_m=p.dc,
                     scan_time_s=_f(m["time"], 1), quality_penalty=_f(m["penalty"], 3)),
        times_s={k: _f(v, 1) for k, v in s["times"].items()},
        line_speeds={str(seg["line"] + 1): seg["v"] for seg in s["segs"] if seg["kind"] == "scan"},
        imu=dict(run_m=p.imu_run, note="straight run at scan altitude before and after the scan window"),
        flags=[f for f in P.flags if f.get("line") in {seg["line"] + 1 for seg in s["segs"] if seg["kind"] == "scan"} or f.get("rule") in ("endurance", "climb") and f["text"].startswith((f"scan {s['index']} ", f"scan {s['index']}:"))],
        waypoints=wps,
        caveat="Altitudes are in the DTM's height system. Check that the autopilot uses the same one before flight.",
    )


def qgc_plan(P, s):
    """QGroundControl .plan (ArduPilot copter), absolute (AMSL) altitudes."""
    T, p = P.T, P.p
    items = []
    jid = 1

    def add(cmd, lat, lon, alt, params=None, frame=0, alt_mode=2):
        nonlocal jid
        prm = params or [0, 0, 0, None, lat, lon, alt]
        items.append({"AMSLAltAboveTerrain": None, "Altitude": alt, "AltitudeMode": alt_mode, "autoContinue": True,
                      "command": cmd, "doJumpId": jid, "frame": frame, "params": prm, "type": "SimpleItem"})
        jid += 1

    def speed(v):
        nonlocal jid
        items.append({"autoContinue": True, "command": 178, "doJumpId": jid, "frame": 2,
                      "params": [1, float(v), -1, 0, 0, 0, 0], "type": "SimpleItem"})
        jid += 1

    wps = s["waypoints"]
    hl = T.to_lonlat(*s["home"])
    top = wps[1]
    add(22, hl[1], hl[0], round(top["z"], 1))  # NAV_TAKEOFF to take-off top (AMSL)
    speed(p.transit_speed)
    cur = p.transit_speed
    for w in wps[2:-1]:
        lon, lat = T.to_lonlat(w["x"], w["y"])
        v = w.get("speed", None) if w["type"] == "scan" else (p.transit_speed if w["type"] == "transit" else None)
        if w["type"] in ("imu run start", "imu run end"):
            v = s["segs"][0]["v"] if w["type"] == "imu run start" else None
        if v is not None and v != cur:
            speed(v)
            cur = v
        add(16, round(lat, 7), round(lon, 7), round(w["z"], 1))
        if w["type"] == "imu run end":
            speed(p.transit_speed)
            cur = p.transit_speed
    add(21, hl[1], hl[0], 0, params=[0, 0, 0, None, hl[1], hl[0], 0], frame=0)
    return {
        "fileType": "Plan", "version": 1, "groundStation": "QGroundControl",
        "geoFence": {"circles": [], "polygons": [], "version": 2},
        "rallyPoints": {"points": [], "version": 2},
        "mission": {"version": 2, "firmwareType": 3, "vehicleType": 2, "cruiseSpeed": p.transit_speed,
                    "hoverSpeed": p.vmin, "globalPlanAltitudeMode": 2,
                    "plannedHomePosition": [round(hl[1], 7), round(hl[0], 7), round(s["z_home"], 1)],
                    "items": items},
    }


def kml(P):
    T = P.T
    out = ['<?xml version="1.0" encoding="UTF-8"?>', '<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>lidarplan</name>',
           '<Style id="poly"><LineStyle><color>ff000000</color><width>3</width></LineStyle><PolyStyle><color>22ffffff</color></PolyStyle></Style>',
           '<Style id="line"><LineStyle><color>ff2b00e4</color><width>3</width></LineStyle></Style>',
           '<Style id="turn"><LineStyle><color>ff808080</color><width>2</width></LineStyle></Style>',
           '<Style id="transit"><LineStyle><color>ffff8800</color><width>2</width></LineStyle></Style>']

    def coords(xy, z):
        lon, lat = T.to_lonlat(np.asarray(xy)[:, 0], np.asarray(xy)[:, 1])
        return " ".join(f"{a:.7f},{b:.7f},{c:.1f}" for a, b, c in zip(lon, lat, z))
    pc = np.array(P.poly.exterior.coords)
    out.append(f'<Placemark><name>polygon</name><styleUrl>#poly</styleUrl><Polygon><altitudeMode>clampToGround</altitudeMode>'
               f'<outerBoundaryIs><LinearRing><coordinates>{coords(pc, np.zeros(len(pc)))}</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>')
    out.append("<Folder><name>lines</name>")
    for e in P.path:
        st = max(1, len(e["xy"]) // 400)
        if e["kind"] == "line":
            out.append(f'<Placemark><name>line {e["line"]+1} ({e["v"]:.1f} m/s)</name><styleUrl>#line</styleUrl><LineString><altitudeMode>absolute</altitudeMode>'
                       f'<coordinates>{coords(e["xy"][::st], e["z"][::st])}</coordinates></LineString></Placemark>')
        else:
            out.append(f'<Placemark><name>turn after line {e["after"]+1}</name><styleUrl>#turn</styleUrl><LineString><altitudeMode>absolute</altitudeMode>'
                       f'<coordinates>{coords(e["xy"][::st], e["z"][::st])}</coordinates></LineString></Placemark>')
    out.append("</Folder><Folder><name>sorties</name>")
    for s in P.sorties:
        w = s["waypoints"]
        out.append(f'<Placemark><name>sortie {s["index"]}</name><styleUrl>#transit</styleUrl><LineString><altitudeMode>absolute</altitudeMode>'
                   f'<coordinates>{coords([[q["x"], q["y"]] for q in w], [q["z"] for q in w])}</coordinates></LineString></Placemark>')
    out.append("</Folder>")
    if P.home:
        hl = T.to_lonlat(*P.home)
        out.append(f'<Placemark><name>home</name><Point><coordinates>{hl[0]:.7f},{hl[1]:.7f},0</coordinates></Point></Placemark>')
    out.append("</Document></kml>")
    return "\n".join(out)


def build_zip(P):
    """All flight files of the plan as zip bytes."""
    if not P.sorties:
        raise ValueError("Flight files need a home point.")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for s in P.sorties:
            z.writestr(f"scan_{s['index']:02d}.json", json.dumps(mission_json(P, s), indent=1, default=_np))
            z.writestr(f"scan_{s['index']:02d}.plan", json.dumps(qgc_plan(P, s), indent=1, default=_np))
        z.writestr("plan.kml", kml(P))
        z.writestr("params.json", json.dumps(P.p.to_dict(), indent=1))
    return buf.getvalue()


def _np(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
