"""Terrain: resample the DTM file opened by the user (any CRS rasterio reads) to a local UTM
grid used by every planning step. Works offline: nothing is downloaded."""
import math
import os

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling, transform as warp_transform
from scipy.ndimage import distance_transform_edt, map_coordinates

ZMIN, ZMAX = -1000.0, 9500.0     # heights outside this are "no data" values that were not declared


def utm_epsg(lon, lat):
    zone = min(int((lon + 180) // 6) + 1, 60)
    return (32600 if lat >= 0 else 32700) + zone


def _transform(a, b, x, y):
    """Arrays or scalars from CRS a to CRS b (x = easting / longitude)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    u, v = warp_transform(a, b, x.ravel().tolist(), y.ravel().tolist())
    return np.array(u).reshape(x.shape)[()], np.array(v).reshape(y.shape)[()]


def dtm_crs(ds):
    """CRS of an open DTM. A file without one is taken as WGS84 lon/lat, like the rest of the
    app does, but only if its bounds can be lon/lat."""
    if ds.crs is not None:
        return ds.crs
    b = ds.bounds
    if -180 <= b.left < b.right <= 180 and -90 <= b.bottom < b.top <= 90:
        return CRS.from_epsg(4326)
    raise ValueError("The DTM file has no coordinate system. Save it with one (for example "
                     "with gdal_edit -a_srs) and open it again.")


class Terrain:
    """Local metric grid. z[iy, ix] at x = x0 + ix*res, y = y0 + iy*res (y grows north)."""

    def __init__(self, z, x0, y0, res, epsg, source="", src_crs=None, missing=None):
        self.z = z.astype("float64")
        self.x0, self.y0, self.res, self.epsg, self.source = x0, y0, res, epsg, source
        self.ny, self.nx = z.shape
        # CRS of the DTM file: polygons come in, and results go out, in this frame
        self.src_crs = CRS.from_user_input(src_crs) if src_crs is not None else CRS.from_epsg(4326)
        # cells the DTM has no data for (their heights were copied from the nearest cell)
        self.missing = np.zeros(z.shape, bool) if missing is None else missing
        self._fwd = Transformer.from_crs(4326, epsg, always_xy=True)
        self._inv = Transformer.from_crs(epsg, 4326, always_xy=True)

    # coordinates
    def to_xy(self, lon, lat):
        return self._fwd.transform(lon, lat)

    def to_lonlat(self, x, y):
        return self._inv.transform(x, y)

    def from_src(self, x, y):
        """DTM frame -> local grid frame. GDAL does this and the resampling, so they agree."""
        return _transform(self.src_crs, CRS.from_epsg(self.epsg), x, y)

    def to_src(self, x, y):
        """Local grid frame -> DTM frame."""
        return _transform(CRS.from_epsg(self.epsg), self.src_crs, x, y)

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

    def is_missing(self, x, y):
        """True where the DTM file has no data (nearest grid cell; True outside the grid)."""
        ix = np.rint((np.asarray(x, float) - self.x0) / self.res).astype(int)
        iy = np.rint((np.asarray(y, float) - self.y0) / self.res).astype(int)
        ok = (ix >= 0) & (iy >= 0) & (ix < self.nx) & (iy < self.ny)
        return np.where(ok, self.missing[np.clip(iy, 0, self.ny - 1), np.clip(ix, 0, self.nx - 1)], True)

    def inside(self, x, y, margin=0.0):
        x0, y0, x1, y1 = self.extent
        return (x >= x0 + margin) & (x <= x1 - margin) & (y >= y0 + margin) & (y <= y1 - margin)


def build_terrain(src_path, points, res=10.0, margin=900.0, log=print, epsg=None):
    """Resample the DTM onto a UTM grid covering `points` [(x, y)] (in the DTM's own CRS) plus
    a margin in metres."""
    with rasterio.open(src_path) as ds:
        crs = dtm_crs(ds)
        px, py = np.array([q[0] for q in points], float), np.array([q[1] for q in points], float)
        if epsg is None:
            lon, lat = _transform(crs, CRS.from_epsg(4326), px, py)
            if not (np.isfinite(lon).all() and np.isfinite(lat).all()):
                raise ValueError("The polygon's coordinates are outside the DTM's coordinate system.")
            epsg = utm_epsg(0.5 * (lon.min() + lon.max()), 0.5 * (lat.min() + lat.max()))
        utm = CRS.from_epsg(epsg)
        xs, ys = _transform(crs, utm, px, py)
        xa, xb = xs.min() - margin, xs.max() + margin
        ya, yb = ys.min() - margin, ys.max() + margin
        nx = int(math.ceil((xb - xa) / res)) + 1
        ny = int(math.ceil((yb - ya) / res)) + 1
        # GDAL writes north-up; build north-up then flip so row 0 = south
        tr = from_origin(xa - res / 2, ya + (ny - 1) * res + res / 2, res, res)
        with WarpedVRT(ds, src_crs=crs, crs=utm, transform=tr, width=nx, height=ny, dtype="float32",
                       src_nodata=ds.nodata, nodata=np.nan, resampling=Resampling.bilinear) as vrt:
            dst = vrt.read(1)
        tags = ds.tags()
    z = dst[::-1].astype("float64")
    bad = ~np.isfinite(z) | (z < ZMIN) | (z > ZMAX)
    if bad.all():
        raise ValueError("The terrain file does not cover this area.")
    if bad.any():
        idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
        z = z[tuple(idx)]
        log(f"Filled {bad.mean()*100:.1f}% missing cells from neighbours")
    src = tags.get("SOURCE", os.path.basename(str(src_path)))
    T = Terrain(z, float(xa), float(ya), res, epsg, src_crs=crs, missing=bad,
                source=f"{src}; vertical {tags.get('VERTICAL_DATUM', 'as in file')}")
    T.path = str(src_path)
    return T
