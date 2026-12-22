"""Terrain: download a window of GEDTM30 (the 30 m model behind T.REX's relief) or open a
GeoTIFF, then resample it to a local UTM grid used by every planning step."""
import hashlib
import math
import os
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from pyproj import Transformer
from scipy.ndimage import map_coordinates

GEDTM30_URL = ("https://s3.opengeohub.org/global/dtm/v1.2/"
               "gedtm_rf_m_30m_s_20060101_20151231_go_epsg.4326.3855_v1.2.tif")
CACHE = Path(os.environ.get("LIDARPLAN_CACHE", Path.home() / ".lidarplan" / "cache"))


def utm_epsg(lon, lat):
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def fetch_gedtm30(lon0, lat0, lon1, lat1, log=print):
    """Read a lon/lat box from the GEDTM30 cloud GeoTIFF. Cached on disk."""
    CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{lon0:.5f},{lat0:.5f},{lon1:.5f},{lat1:.5f}".encode()).hexdigest()[:16]
    out = CACHE / f"gedtm30_{key}.tif"
    if out.exists():
        log(f"Terrain from cache: {out.name}")
        return str(out)
    log("Downloading GEDTM30 window from s3.opengeohub.org …")
    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
               GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="2")
    with rasterio.Env(**env):
        with rasterio.open(GEDTM30_URL) as ds:
            win = from_bounds(lon0, lat0, lon1, lat1, ds.transform).round_offsets().round_lengths()
            a = ds.read(1, window=win).astype("float32")
            tr = ds.window_transform(win)
            nod = ds.nodata
    a[(a > 1e30) | ~np.isfinite(a)] = np.nan
    if nod is not None:
        a[a == nod] = np.nan
    prof = dict(driver="GTiff", height=a.shape[0], width=a.shape[1], count=1, dtype="float32",
                crs="EPSG:4326", transform=tr, nodata=np.nan, compress="deflate")
    with rasterio.open(out, "w", **prof) as d:
        d.write(a, 1)
        d.update_tags(VERTICAL_DATUM="EGM2008/EPSG:3855", SOURCE="OpenGeoHub GEDTM30 v1.2 (relief used by T.REX)")
    log(f"Saved {a.shape[1]}×{a.shape[0]} cells to cache")
    return str(out)


class Terrain:
    """Local metric grid. z[iy, ix] at x = x0 + ix*res, y = y0 + iy*res (y grows north)."""

    def __init__(self, z, x0, y0, res, epsg, source=""):
        self.z = z.astype("float64")
        self.x0, self.y0, self.res, self.epsg, self.source = x0, y0, res, epsg, source
        self.ny, self.nx = z.shape
        self._fwd = Transformer.from_crs(4326, epsg, always_xy=True)
        self._inv = Transformer.from_crs(epsg, 4326, always_xy=True)

    # coordinates
    def to_xy(self, lon, lat):
        return self._fwd.transform(lon, lat)

    def to_lonlat(self, x, y):
        return self._inv.transform(x, y)

    @property
    def extent(self):
        return (self.x0, self.y0, self.x0 + (self.nx - 1) * self.res, self.y0 + (self.ny - 1) * self.res)

    def h(self, x, y):
        """Bilinear ground height; edge values outside the grid."""
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        ix = (x - self.x0) / self.res
        iy = (y - self.y0) / self.res
        return map_coordinates(self.z, [iy.ravel(), ix.ravel()], order=1, mode="nearest").reshape(x.shape)

    def normal(self, x, y):
        """Unit surface normal (nx, ny, nz) from the DTM gradient."""
        e = self.res
        gx = (self.h(x + e, y) - self.h(x - e, y)) / (2 * e)
        gy = (self.h(x, y + e) - self.h(x, y - e)) / (2 * e)
        n = np.stack([-gx, -gy, np.ones_like(gx)], -1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def inside(self, x, y, margin=0.0):
        x0, y0, x1, y1 = self.extent
        return (x >= x0 + margin) & (x <= x1 - margin) & (y >= y0 + margin) & (y <= y1 - margin)


def build_terrain(src_path, lon0, lat0, lon1, lat1, res=10.0, margin=800.0, log=print, epsg=None):
    """Resample a GeoTIFF onto a UTM grid covering the lon/lat box plus a margin."""
    lonc, latc = 0.5 * (lon0 + lon1), 0.5 * (lat0 + lat1)
    epsg = epsg or utm_epsg(lonc, latc)
    fwd = Transformer.from_crs(4326, epsg, always_xy=True)
    xs, ys = fwd.transform([lon0, lon1, lon0, lon1], [lat0, lat0, lat1, lat1])
    xa, xb = min(xs) - margin, max(xs) + margin
    ya, yb = min(ys) - margin, max(ys) + margin
    nx = int(math.ceil((xb - xa) / res)) + 1
    ny = int(math.ceil((yb - ya) / res)) + 1
    dst = np.full((ny, nx), np.nan, "float32")
    # rasterio writes north-up; build north-up then flip so row 0 = south
    tr = from_origin(xa - res / 2, ya + (ny - 1) * res + res / 2, res, res)
    with rasterio.open(src_path) as ds:
        reproject(rasterio.band(ds, 1), dst, dst_transform=tr, dst_crs=f"EPSG:{epsg}",
                  dst_nodata=np.nan, resampling=Resampling.bilinear)
        tags = ds.tags()
    z = dst[::-1].astype("float64")
    bad = ~np.isfinite(z)
    if bad.all():
        raise ValueError("The terrain file does not cover this area.")
    if bad.any():
        from scipy.ndimage import distance_transform_edt
        idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
        z = z[tuple(idx)]
        log(f"Filled {bad.mean()*100:.1f}% missing cells from neighbours")
    src = tags.get("SOURCE", os.path.basename(src_path))
    return Terrain(z, xa, ya, res, epsg, source=f"{src}; vertical {tags.get('VERTICAL_DATUM', 'as in file')}")


def lonlat_box(points, pad_deg=0.0):
    lons = [p[0] for p in points]
    lats = [p[1] for p in points]
    return min(lons) - pad_deg, min(lats) - pad_deg, max(lons) + pad_deg, max(lats) + pad_deg
