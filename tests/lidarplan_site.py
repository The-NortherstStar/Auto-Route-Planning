"""A made-up mountain site for the lidarplan tests: an escarpment, a main wadi and a
tributary. No survey data. Not a test file itself."""
import math

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import transform

CX, CY = 700_000.0, 3_615_000.0          # centre, UTM 36N


def ground(x, y):
    """Height at x, y metres from the site centre."""
    ye = 150 + 120 * np.sin(x / 600)                 # escarpment line
    yw = -250 + 80 * np.sin(x / 450 + 1)             # main wadi
    g = 180 + 170 / (1 + np.exp(-(y - ye) / 110))    # plateau to the north
    g = g - 55 * np.exp(-((y - yw) / 90) ** 2)
    between = 1 / (1 + np.exp((y - ye) / 30)) / (1 + np.exp(-(y - yw) / 30))
    g = g - 30 * np.exp(-((x - 300) / 70) ** 2) * between
    return g + 12 * np.sin(x / 130) * np.cos(y / 170)


def write_dtm(path, epsg=32636, half=1600.0, res=10.0, nodata=-9999.0, hole=None,
              with_crs=True):
    """The site as a GeoTIFF in any CRS (res in metres). hole = (x0, y0, x1, y1), metres from
    the centre, is left without data."""
    crs, utm = CRS.from_epsg(epsg), CRS.from_epsg(32636)
    (cx,), (cy,) = transform(utm, crs, [CX], [CY])
    if crs.is_geographic:
        rx, ry = res / (111_320 * math.cos(math.radians(cy))), res / 110_540
    else:
        rx = ry = res
    n = int(2 * half / res)
    cols, rows = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5)
    X, Y = cx + (cols - n / 2) * rx, cy + (n / 2 - rows) * ry
    ux, uy = transform(crs, utm, X.ravel().tolist(), Y.ravel().tolist())
    dx, dy = np.array(ux).reshape(X.shape) - CX, np.array(uy).reshape(X.shape) - CY
    z = ground(dx, dy).astype("float32")
    if hole:
        z[(dx > hole[0]) & (dx < hole[2]) & (dy > hole[1]) & (dy < hole[3])] = nodata
    with rasterio.open(path, "w", driver="GTiff", height=n, width=n, count=1, dtype="float32",
                       crs=crs if with_crs else None, nodata=nodata,
                       transform=from_origin(cx - n / 2 * rx, cy + n / 2 * ry, rx, ry)) as d:
        d.write(z, 1)
    return str(path)


def hexagon(r=450.0, epsg=32636):
    """A hexagonal survey area around the centre, in the DTM's CRS."""
    a = np.radians(60 * np.arange(6))
    xs, ys = transform(CRS.from_epsg(32636), CRS.from_epsg(epsg),
                       (CX + r * np.cos(a)).tolist(), (CY + r * np.sin(a)).tolist())
    return list(zip(xs, ys))


def write_grid(path, f, half=900.0, res=10.0):
    """A square UTM DTM around the centre with heights f(dx, dy)."""
    n = int(2 * half / res)
    d = (np.arange(n) + 0.5) * res - half
    DX, DY = np.meshgrid(d, -d)
    with rasterio.open(path, "w", driver="GTiff", height=n, width=n, count=1, dtype="float32", crs="EPSG:32636",
                       transform=from_origin(CX - half, CY + half, res, res)) as ds:
        ds.write(f(DX, DY).astype("float32"), 1)
    return str(path)


def two_slopes(x, y):
    """Two steep slopes meeting in a ridge along the diagonal x = -y: the south-west side falls to
    the south, the north-east side to the east."""
    return 500 - 0.55 * np.maximum(x, -y)


def gully(x, y):
    """A slope falling to the south, cut by a deep straight gully down the middle."""
    return 400 + 0.22 * y - 75 * np.exp(-(x / 55) ** 2)


def box_around(hx, hy):
    return [(CX - hx, CY - hy), (CX + hx, CY - hy), (CX + hx, CY + hy), (CX - hx, CY + hy)]
