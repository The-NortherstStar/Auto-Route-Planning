# Auto-Route-Planning

A drone LiDAR survey route planner that generates lawnmower-pattern flight paths
from Digital Terrain Model (DTM) data, holding a constant altitude above ground
level (AGL) across complex terrain, and predicts/validates per-m² point density.

It is a **native Qt desktop application** — no web server, no browser.

> **Branch `Civilian-Network`.** This is the version for a computer with internet: it can download
> open terrain (GEDTM30) for the survey area. Everything else is the same as on `Full-Mission-Plan`,
> the version for the standalone machine, and still works offline from a DTM file.
> It has its own program name, install folder and settings, so both can be installed on one computer.

## Features

- Open terrain: download the global 30 m bare-earth model GEDTM30 for an area (see [Open terrain](#open-terrain))
- Native offline map canvas: DTM shaded-relief with pan/zoom; travel over a DTM of any size, sharpened where you look; set the survey polygon by drawing or entering coordinates
- Constant-altitude planner (Tools menu): terrain-adaptive lawnmower path generation (constant AGL per pass, contour-aligned)
- Analytical point-density estimate with optional CHM vegetation thinning (the CHM is validated against the DTM before use)
- Scan frequency derived for a square (isotropic) point pattern from the flight geometry (AGL, speed, pulse rate, FOV), clamped to the mirror's 50–400 lines/s
- Map review: drag the polygon's corners, step through lines, hover a ground cell to see which lines give it its density and why it is thin, play the flights, compare plan versions side by side
- Terrain-following plans ("Paper C"): curved contour lines with calm altitudes (few, gentle changes of vertical speed), kept inside the first MTA zone, split into scans (one scan = one flight); every setting editable, figures and charts per scan and line, line editing, 3-D view, flight files (see [Paper C planner](#paper-c-planner))
- HELIOS++ LiDAR simulation to validate density (runs off the UI thread)
- Under-density overlay colour-coded by failure cause — beyond scanner range (red), occlusion shadow (purple), thin/under-target (orange), not covered (grey) — with a "why cells fail" legend; HELIOS voids in red
- Export waypoints as GeoJSON or CSV; save HELIOS trajectory / survey XML

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS
pip install -r requirements-desktop.txt
```

## Usage

```bash
python desktop.py
```

> For a full step-by-step walkthrough (parameters, reading results, HELIOS
> validation, exports, troubleshooting) see **[USER_GUIDE.md](USER_GUIDE.md)**.

1. **Pick area on map** and draw the survey polygon on a street map, or **Open DTM** and draw it with the **Polygon** tool, or type or load it. Its corners can be changed at any time.
2. Set the density target, height and drone settings in *Setup*, and click **Plan**.
3. Review it in *Result*: safety, data quality, time, each scan and line, and the density of any ground cell under the cursor.
4. Change settings or lines, plan again, and **Compare** the versions.
5. Set a home point and export the flight files.

The earlier constant-altitude planner is under *Tools*.

HELIOS++ is bundled into the packaged app (see Packaging). For development,
`src/helios_setup.py` can download and install it on an internet-connected machine.

## Paper C planner

The `lidarplan/` package is the planner written by
[TamirHB4](https://github.com/TamirHB4/lidarplan), following the engineering paper it calls
"Paper C". It was imported here as a package of the app, without its web server and web page;
`lidarplan/__init__.py` lists what was changed. It plans from the DTM opened in the app, in any
coordinate system rasterio reads.

## Open terrain

**Pick area on map…** shows OpenStreetMap (`ui/tile_map.py`): draw the polygon there, without knowing
any coordinates. It then gets the part of [GEDTM30](https://github.com/openlandmap/GEDTM30) v1.2
(OpenGeoHub) around the polygon, or around the middle of the map if none is drawn, from `s3.opengeohub.org`, as Tamir's original
lidarplan does (`lidarplan/gedtm.py`). It is saved as a GeoTIFF in `%USERPROFILE%\.lidarplan\cache`
(or `LIDARPLAN_CACHE`) and opened like any DTM.

- The places looked at are sent to `tile.openstreetmap.org`. Map tiles are kept in the same folder.
- The model has 30 m cells; the file has 10 m cells, interpolated. Gullies narrower than about 60 m
  are smoothed away.
- Heights are above EGM2008.
- **Around the Dead Sea it is wrong**: it stops near -320 m, about 100 m above the real shore. The app
  warns when an area reaches below -300 m.
- The file declares a scale of 0.1, but its values are already metres. The scale is not applied.

## Packaging (standalone .exe)

`build.ps1` builds the app and bakes HELIOS++ into a single self-contained folder:

```powershell
.\.venv\Scripts\Activate.ps1
.\build.ps1
```

It runs PyInstaller (onedir) into `C:\route_planner_build` (off OneDrive, to dodge
file locks), then copies the HELIOS++ install (default `C:\helios_bin`) into the
bundle as `helios\`. The result —

```
C:\route_planner_build\dist\LidarRoutePlannerCivilian\
```

— is fully self-contained (its own Python, all libraries, and HELIOS): copy that
one folder to the target machine (same OS + architecture) and run
`LidarRoutePlannerCivilian.exe`. **No Python or dependencies are needed on the target.**

Flags: `-SkipHelios` (exe only), `-HeliosSource <dir>`, `-BuildRoot <dir>`. Drop a
`assets/app.ico` to brand the executable.

### CI and releases (GitHub Actions)

Every push and PR runs `.github/workflows/ci.yml`:

1. **Lint**: `ruff` with bug-only rules (undefined names, unused imports, syntax errors).
2. **Tests**: `pytest` on Windows, twice: with numba and without it (the NumPy fallback).
3. **Build**: `build.ps1` builds the .exe from the pinned `requirements-lock.txt`, then
   runs the packaged `LidarRoutePlannerCivilian.exe --self-test`.
4. **Installer**: builds the installer, installs it silently, self-tests the installed app
   and uninstalls it.
5. **Artifacts**: the tested installer, the tested bundle and the self-test report (log + screenshot) can be
   downloaded from the run page.

To **release**, push a version tag:

```powershell
git tag v1.2.0
git push origin v1.2.0
```

`release.yml` runs the full CI for that version, which also stamps the version into the
window title. It then publishes a GitHub Release containing:

- the installer
- a portable zip of the bundle
- the offline dev kit
- `SHA256SUMS.txt`

On the standalone machine, check that the copy is intact with
`Get-FileHash <file> -Algorithm SHA256`.

To check any build by hand, including on the standalone machine, run
`LidarRoutePlannerCivilian.exe --self-test C:\some\folder`. It writes `selftest.log` and
`selftest.png` there and exits with code 0 if everything works.

Dependencies are pinned in `requirements-lock.txt`. Dependabot proposes monthly updates
as PRs, and CI tests each one. To lint locally before each commit, run
`pip install pre-commit` and then `pre-commit install`.

### Developing on an offline (air-gapped) machine

To **edit, run, and rebuild** the app with no internet, use the offline-kit scripts.
The one online step happens on a connected machine; the standalone never connects.

**1. On a connected machine — build the kit:**

```powershell
.\make_offline_kit.ps1 -PyVersion 3.12.10
```

This writes `offline_kit\` inside the repo (gitignored): a `wheelhouse\` of every
dependency (built for the target Python / `win_amd64`), the matching CPython
installer, a full-history `repo.bundle`, and `install_offline.ps1`. Flags:
`-KitDir <dir>`, `-SkipPythonInstaller`, `-SkipBundle`.

**2. Copy** the whole `offline_kit\` folder to the air-gapped machine.

**3. On the air-gapped machine — from inside the kit folder:**

```powershell
# if Python isn't installed, first run python-3.12.10-amd64.exe (tick "Add to PATH")
.\install_offline.ps1 -RepoRoot C:\Users\<you>\projects\Auto-Route-Planning
```

It clones the repo (if absent), creates `.venv`, and installs everything from the
wheelhouse with **no network**. Then `python desktop.py` runs your edits and
`.\build.ps1` produces a fresh bundle — all offline.

> ⚠ The wheelhouse is **Python-version-specific**: `-PyVersion` when building the kit
> must match the Python on the standalone (3.12 / 3.11 have the best wheel coverage).
> Keep the repo **outside OneDrive** — its sync can corrupt `.git`.

## Project Structure

```
Auto-Route-Planning/
├── desktop.py            # Entry point (PySide6)
├── build.ps1             # Build .exe + bake in HELIOS (self-contained bundle)
├── make_offline_kit.ps1  # Build an offline dev kit (wheelhouse + installer) on a connected machine
├── install_offline.ps1   # Stand up the dev env from that kit on an air-gapped machine
├── requirements-desktop.txt
├── desktop.spec          # PyInstaller build spec
├── assets/               # App icon (app.ico) + generator
├── data/                 # DTM/CHM + HELIOS scanner/platform XML
├── ui/
│   ├── main_window.py    # Window: params sidebar · map · results
│   ├── canvasmap.py      # Native offline DTM map (QGraphicsView)
│   ├── planning.py       # Qt-free glue to the src/ model
│   └── helios.py         # HELIOS++ validation worker + dialog
└── src/
    ├── dtm.py            # DTM raster reader (bilinear interpolation)
    ├── route_planner.py  # Lawnmower path generation + AGL computation
    ├── density_estimate.py
    ├── helios_integration.py / helios_setup.py / helios_config.py
    ├── terrain_converter.py  # DTM → OBJ mesh for HELIOS
    ├── viewer.py         # Standalone matplotlib viewer (optional)
    └── main.py           # CLI route generator (optional)
```

## Dependencies

| Package | Purpose |
|---------|---------|
| `PySide6` | Qt desktop UI |
| `rasterio` | GeoTIFF raster I/O |
| `shapely` | Polygon geometry |
| `numpy` / `pandas` | Numerics |
| `matplotlib` | Relief colormaps / optional viewer |
| `Pillow` | Image handling |
| `laspy` | HELIOS++ LAS point-cloud readback |
