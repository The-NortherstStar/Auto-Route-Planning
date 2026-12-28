"""Open terrain: download the part of GEDTM30 (OpenGeoHub's global 30 m bare-earth model) around
an area and save it as a GeoTIFF the app opens like any other DTM. Needs internet.

From TamirHB4's lidarplan (terrain.fetch_gedtm30). Changed here: the file is written in the CRS
the survey is worked in instead of lon/lat, and heights the model does not have are reported."""
import hashlib
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.errors import RasterioError
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling

URL = ("https://s3.opengeohub.org/global/dtm/v1.2/"
       "gedtm_rf_m_30m_s_20060101_20151231_go_epsg.4326.3855_v1.2.tif")
HOST = "s3.opengeohub.org"
SOURCE = "OpenGeoHub GEDTM30 v1.2"
DATUM = "EGM2008/EPSG:3855"
RES_M = 10.0              # cells written; the model itself has 30 m cells
MAX_SIDE_M = 30_000.0
NODATA = -9999.0
# Around the Dead Sea the model stops near -320 m (checked: the shore reads -324 m at Ein Gedi,
# in reality below -400 m), so heights lower than this can be about 100 m too high.
FLOOR_M = -300.0


def cache_dir():
    return Path(os.environ.get("LIDARPLAN_CACHE") or Path.home() / ".lidarplan" / "cache")


def cell_size(crs, bounds):
    """Cell size (x, y) of about RES_M in the units of `crs`."""
    if crs.is_geographic:
        lat = math.radians(0.5 * (bounds[1] + bounds[3]))
        return RES_M / (111_320 * math.cos(lat)), RES_M / 110_540
    r = RES_M / crs.linear_units_factor[1]
    return r, r


def fetch(bounds, crs, url=None):
    """Download the model for bounds (x0, y0, x1, y1) in `crs`; returns the path of a GeoTIFF in
    that CRS. The same area is downloaded once, then taken from the cache."""
    crs = CRS.from_user_input(crs)
    x0, y0, x1, y1 = map(float, bounds)
    key = hashlib.sha1(f"{crs.to_wkt()}|{x0:.6f},{y0:.6f},{x1:.6f},{y1:.6f}".encode()).hexdigest()[:16]
    out = cache_dir() / f"gedtm30_{key}.tif"
    if out.exists():
        return str(out)
    rx, ry = cell_size(crs, (x0, y0, x1, y1))
    w, h = math.ceil((x1 - x0) / rx), math.ceil((y1 - y0) / ry)
    limit = MAX_SIDE_M / RES_M * 1.05
    if w < 2 or h < 2 or w > limit or h > limit:
        raise ValueError(f"The area must be at most {MAX_SIDE_M / 1000:.0f} km on each side.")
    tr = from_origin(x0, y1, rx, ry)
    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
               GDAL_HTTP_CONNECTTIMEOUT="15", GDAL_HTTP_TIMEOUT="60",
               GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="2")
    try:
        # The stored values are metres. The file also declares a scale of 0.1, which is wrong and
        # must not be applied (neither read() nor the VRT does).
        with rasterio.Env(**env), rasterio.open(url or URL) as ds, \
                WarpedVRT(ds, crs=crs, transform=tr, width=w, height=h, dtype="float32",
                          src_nodata=ds.nodata, nodata=NODATA, resampling=Resampling.bilinear) as vrt:
            a = vrt.read(1)
    except RasterioError as e:
        raise OSError(f"The terrain could not be downloaded from {HOST}. Check the internet "
                      f"connection, and that a proxy or firewall allows that address.\n\n{e}") from e
    a[~np.isfinite(a) | (np.abs(a) > 9500)] = NODATA
    if (a == NODATA).all():
        raise ValueError("The model has no heights there (sea, or outside its coverage).")
    out.parent.mkdir(parents=True, exist_ok=True)
    # written beside the final name and then renamed: a broken file never enters the cache
    fd, tmp = tempfile.mkstemp(suffix=".tif", dir=out.parent)
    os.close(fd)
    try:
        with rasterio.open(tmp, "w", driver="GTiff", width=w, height=h, count=1, dtype="float32",
                           crs=crs, transform=tr, nodata=NODATA, compress="deflate") as d:
            d.write(a, 1)
            d.update_tags(SOURCE=SOURCE, VERTICAL_DATUM=DATUM)
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return str(out)


def below_floor(path):
    """True if part of a downloaded file is so low that its heights cannot be trusted."""
    with rasterio.open(path) as d:
        a = d.read(1, masked=True)
    return bool(a.count()) and float(a.min()) < FLOOR_M

