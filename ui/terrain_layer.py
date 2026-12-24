"""The terrain picture under the map: a coarse picture of the whole DTM that is always there, and a
sharp one of what is in view, read in the background as the map is moved and zoomed. So a DTM of
any size can be travelled freely without waiting and without holding it in memory."""
import math
import threading
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from PySide6.QtCore import QObject, QRectF, Qt, Signal
from PySide6.QtGui import QImage, QPixmap, QTransform
from PySide6.QtWidgets import QGraphicsPixmapItem
from rasterio.enums import Resampling
from rasterio.windows import Window

EMPTY = (22, 24, 27)            # ground without data
STEEPER = 2.0                   # slopes are shaded this much steeper than they are
DETAIL_PX = 5_000_000           # most pixels of the sharp picture
PAD = 0.35                      # it reaches this share of the view beyond each edge
_LUT = (255 * plt.get_cmap('gist_earth')(np.linspace(0.15, 0.85, 256))[:, :3]).astype(np.float32)


def valid_range(arr, nodata):
    """(lowest, highest) height with data."""
    ok = np.isfinite(arr) if nodata is None else np.isfinite(arr) & (arr != nodata)
    return (float(arr[ok].min()), float(arr[ok].max())) if ok.any() else (0.0, 1.0)


def shaded_relief(arr, nodata, cell_m, zrange):
    """(rows, columns, 3) picture: colour by height within zrange, light from the north-west.
    cell_m = metres per pixel, so a slope looks the same at every resolution."""
    a = np.asarray(arr, np.float32)
    ok = np.isfinite(a) if nodata is None else np.isfinite(a) & (a != nodata)
    lo, hi = zrange
    a = np.where(ok, a, lo)
    rgb = _LUT[np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)]
    if min(a.shape) > 1:
        # Row numbers grow southwards: the surface normal is (-dz/dx, +dz/drow, 1)
        dy, dx = np.gradient(a)
        k = STEEPER / max(cell_m, 1e-6)
        dx *= k
        dy *= k
        light = np.clip((0.5 * dx + 0.5 * dy + math.sqrt(0.5)) / np.sqrt(dx * dx + dy * dy + 1), 0, 1)
        rgb = rgb * (0.45 + 0.55 * light)[..., None]
    rgb[~ok] = EMPTY
    return np.ascontiguousarray(rgb.astype(np.uint8))


def read_window(path, array, nodata, box, step):
    """Heights of native pixels box = (c0, r0, c1, r1), every `step`th. Opens the file itself:
    GDAL datasets must not be shared between threads."""
    c0, r0, c1, r1 = box
    if array is not None:
        return array[r0:r1:step, c0:c1:step]
    shape = (max(1, -(-(r1 - r0) // step)), max(1, -(-(c1 - c0) // step)))
    with rasterio.open(path) as ds:
        return ds.read(1, window=Window(c0, r0, c1 - c0, r1 - r0), out_shape=shape,
                       resampling=Resampling.average if step > 1 else Resampling.nearest)


def _pixmap(rgb):
    h, w, _ = rgb.shape
    return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888))


class TerrainLayer(QObject):
    """Owns the two terrain pictures of one scene. Scene units are overview pixels."""
    _ready = Signal(object)

    def __init__(self, scene, parent=None):
        super().__init__(parent)
        self.scene = scene
        self._pool = ThreadPoolExecutor(1)
        self._lock = threading.Lock()
        self._gen = 0
        self._ready.connect(self._show)
        self.dtm = None
        self._forget()

    def _forget(self):
        self.base = self.detail = None
        self._box = self._step = self._asked = None
        self.zrange = None

    def clear(self):
        """The scene was emptied: forget its pictures and drop what is still being read."""
        with self._lock:
            self._gen += 1
        self.dtm = None
        self._forget()

    def close(self):
        self.clear()
        self._pool.shutdown(wait=False, cancel_futures=True)

    def start(self, dtm, cell_m, first=None):
        """Show `dtm`. The whole picture comes at once, or, with first = (c0, r0, c1, r1), after
        that window: the whole of a giant DTM can take long to read."""
        self.dtm, self.cell_m = dtm, cell_m
        _, self.stride, self.shape = dtm.overview_grid()
        self._array = getattr(dtm, 'array', None)
        self.path = dtm.src.name
        if first is None or self._array is not None or self.stride == 1:
            arr = dtm.overview_array()[0]
            self.zrange = valid_range(arr, dtm.nodata)
            self._set_base(shaded_relief(arr, dtm.nodata, cell_m * self.stride, self.zrange))
            return
        step = self._fit_step(first)
        arr = read_window(self.path, None, dtm.nodata, first, step)
        self.zrange = valid_range(arr, dtm.nodata)
        self._set_detail(first, step, shaded_relief(arr, dtm.nodata, cell_m * step, self.zrange))
        self._submit(None, 0)

    @staticmethod
    def _fit_step(box):
        return max(1, math.ceil(math.sqrt((box[2] - box[0]) * (box[3] - box[1]) / DETAIL_PX)))

    # ---------------------------------------------------------------- the two pictures
    def _set_base(self, rgb):
        self.base = QGraphicsPixmapItem(_pixmap(rgb))
        self.base.setTransformationMode(Qt.SmoothTransformation)
        self.base.setZValue(-2)
        self.scene.addItem(self.base)

    def _set_detail(self, box, step, rgb):
        if self.detail is not None:
            self.scene.removeItem(self.detail)
        self.detail = QGraphicsPixmapItem(_pixmap(rgb))
        self.detail.setTransformationMode(Qt.SmoothTransformation)
        self.detail.setZValue(-1)
        k = self.per_native()
        self.detail.setTransform(QTransform(k[0] * step, 0, 0, k[1] * step, box[0] * k[0], box[1] * k[1]))
        self.scene.addItem(self.detail)
        self._box, self._step = box, step

    def per_native(self):
        """Scene units per native pixel, across and down."""
        if self._array is not None:
            return 1 / self.stride, 1 / self.stride
        return self.shape[1] / self.dtm.width, self.shape[0] / self.dtm.height

    # ---------------------------------------------------------------- following the view
    def look(self, rect, zoom):
        """The view shows scene rect `rect` at `zoom` screen pixels per scene unit: read a sharper
        picture of it if the one shown is too coarse or does not reach far enough."""
        if self.dtm is None or self.stride == 1:
            return
        if zoom <= 1.2 and self.base is not None:                   # the overview is sharp enough
            return
        kx, ky = self.per_native()
        full = QRectF(0, 0, self.dtm.width, self.dtm.height)
        seen = QRectF(rect.x() / kx, rect.y() / ky, rect.width() / kx, rect.height() / ky) & full
        if seen.isEmpty():
            return
        w, h = PAD * seen.width(), PAD * seen.height()
        want = seen.adjusted(-w, -h, w, h) & full
        box = (int(want.left()), int(want.top()), math.ceil(want.right()), math.ceil(want.bottom()))
        step = max(self._fit_step(box), int(1 / max(zoom * kx, 1e-9)))
        for have in (self._asked, (self._box, self._step)):
            if have and have[0] and have[1] <= step and QRectF(
                    have[0][0], have[0][1], have[0][2] - have[0][0], have[0][3] - have[0][1]).contains(seen):
                return
        self._asked = (box, step)
        self._submit(box, step)

    def _submit(self, box, step):
        with self._lock:
            gen = self._gen
        job = (gen, self.dtm, self.path, self._array, self.dtm.nodata, box, step, self.cell_m, self.stride,
               self.shape, self.zrange)
        self._pool.submit(self._read, job)

    def _read(self, job):
        """Runs on the background thread."""
        gen, dtm, path, array, nodata, box, step, cell_m, stride, shape, zrange = job
        try:
            if gen != self._gen or box is not None and self._asked != (box, step):
                return                                              # no longer wanted
            if box is None:
                with rasterio.open(path) as ds:
                    arr = ds.read(1, out_shape=shape, resampling=Resampling.average)
                zrange = valid_range(arr, nodata)
                rgb = shaded_relief(arr, nodata, cell_m * stride, zrange)
            else:
                rgb = shaded_relief(read_window(path, array, nodata, box, step), nodata, cell_m * step, zrange)
            self._ready.emit((gen, box, step, rgb, zrange))
        except (OSError, RuntimeError, rasterio.errors.RasterioError):
            pass                                                    # keep the coarser picture

    def _show(self, got):
        gen, box, step, rgb, zrange = got
        if gen != self._gen:
            return
        if box is None:
            self._set_base(rgb)
            if zrange != self.zrange:                               # the same colours everywhere
                self.zrange, self._asked = zrange, None
                if self._box is not None:
                    self._asked = (self._box, self._step)
                    self._submit(self._box, self._step)
        elif zrange == self.zrange:
            self._set_detail(box, step, rgb)
