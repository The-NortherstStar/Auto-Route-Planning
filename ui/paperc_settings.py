"""Settings of the Paper C planner: every field of lidarplan's Params, with its default."""
from dataclasses import replace

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QPushButton, QToolButton,
    QVBoxLayout, QWidget,
)

from lidarplan.params import LABELS, Params, problems
from lidarplan.profile import design_speed

from .collapsible import CollapsibleSection

# section -> [(field, lowest, highest, decimals, step, explanation)]
SECTIONS = [
    ('Survey targets', [
        ('rho', 1, 5000, 0, 10, 'Points per m² of surface that every cell should reach.'),
        ('hlo', 10, 1000, 1, 5, 'Lines never fly lower than this above the ground. Used with Calm altitude off.'),
        ('hhi', 10, 1500, 1, 5, 'Lines stay below this above the ground unless the terrain is too steep. Used with Calm altitude off.'),
        ('omega', 0, 0.5, 2, 0.05, 'Smallest side overlap between neighbouring lines (0.2 = 20 %).'),
        ('qstar', 0.5, 1, 2, 0.01, 'Share of the ground between two lines that must reach the density target.'),
    ]),
    ('Lift', [
        ('calm', 0, 1, 0, 1, 'Change the vertical speed as little as possible: long steady stretches, gentle '
                             'changes, anywhere within the allowed difference from the desired height. '
                             'Off = Paper C: level pieces and ramps at the full climb rate, close to the ground.'),
        ('h', 10, 1000, 1, 5, 'Height above ground to aim for.'),
        ('htol', 0.02, 0.6, 2, 0.05, 'How far a line may be from the desired height (0.3 = 30 % lower or higher).'),
        ('azmax', 0.02, 3, 2, 0.05, 'Vertical speed never changes faster than this.'),
        ('mta', 0, 1, 0, 1, 'Keep the scan fan where a pulse returns before the next one is sent '
                            '(range below c / 2 / pulse rate), as far as the terrain allows. Ground '
                            'beyond that does not count towards the density.'),
        ('mta_margin', 0, 0.3, 2, 0.01, 'Stay this much inside the MTA range (0.05 = 5 %).'),
    ]),
    ('Scanner', [
        ('fp', 10_000, 5_000_000, 0, 50_000, 'Laser pulses per second.'),
        ('fov_deg', 10, 140, 1, 5, 'Full scan angle across the line.'),
        ('rmax', 20, 3000, 0, 10, 'Farthest distance that still returns points at this pulse rate.'),
    ]),
    ('Drone', [
        ('vmin', 0.5, 50, 1, 0.5, 'Slowest line speed the planner may choose.'),
        ('vmax', 0.5, 50, 1, 0.5, 'Fastest line speed the planner may choose.'),
        ('wup', 0.1, 20, 2, 0.1, 'Fastest climb along a line.'),
        ('wdn', 0.1, 20, 2, 0.1, 'Fastest descent along a line.'),
        ('rt', 1, 500, 0, 5, 'Radius of the turns between lines.'),
    ]),
    ('Scans', [
        ('K', 30, 7200, 0, 30, 'Longest scan (one flight) in seconds, turns included, transit not.'),
        ('dc', 0, 500, 0, 10, 'Where a line is cut between two scans, the second repeats this much of it.'),
        ('lref', 10, 5000, 0, 50, 'Partial lines shorter than this count as poorer quality.'),
        ('lhard', 10, 2000, 0, 10, 'Partial lines are never shorter than this.'),
        ('lamM', 0, 100, 2, 0.1, 'Weight on the number of scans: low = longer strips, high = fewer scans.'),
        ('cut_step', 1, 200, 0, 5, 'Spacing of the places where a line may be cut.'),
    ]),
    ('Take-off and transit', [
        ('transit_speed', 0.5, 50, 1, 0.5, 'Speed between home and the scan.'),
        ('transit_clear', 5, 500, 0, 5, 'Lowest height above ground in transit.'),
        ('takeoff_climb', 5, 500, 0, 5, 'Straight climb above home before transit.'),
        ('endurance_min', 1, 600, 0, 1, 'Battery time of one flight.'),
        ('reserve', 0, 0.9, 2, 0.05, 'Share of the battery time kept in reserve.'),
        ('imu_run', 0, 500, 0, 5, 'Straight run before and after each scan.'),
    ]),
    ('Terrain split', [
        ('regions', 0, 1, 0, 1, 'Give parts of the polygon with different slope directions their own '
                                'family of lines. Lines follow the ground better there, but there are '
                                'more of them and more turns: compare the total time with and without.'),
        ('region_cost', 0.05, 50, 2, 0.25, 'Higher = fewer, larger regions.'),
        ('corridors', 0, 1, 0, 1, 'Fly a line of its own along the floor of a deep side valley, and let '
                                  'the lines that cross it stay high over it.'),
        ('cor_depth', 5, 500, 0, 5, 'Side valleys shallower than this are ignored.'),
        ('cor_angle', 0, 90, 0, 5, 'Side valleys that cross the lines at a smaller angle are ignored.'),
    ]),
    ('Fine tuning', [
        ('lam', 20, 2000, 0, 20, 'Terrain is smoothed over this length before lines follow its contours.'),
        ('rmin', 20, 5000, 0, 20, 'Lines never bend tighter than this.'),
        ('Lmin', 0, 1000, 0, 5, 'Narrow pits up to this length may be overflown above the ceiling.'),
        ('runout', 0, 500, 0, 5, 'Lines run on this far past the polygon.'),
        ('du', 0.5, 20, 1, 0.5, 'Spacing of the points along a line.'),
        ('grid', 1, 50, 1, 1, 'Cell size of the terrain grid used for planning.'),
        ('dens_cell', 1, 50, 1, 1, 'Cell size of the density check.'),
    ]),
]
SWITCHES = ('calm', 'mta', 'regions', 'corridors')
ONLY_CALM = ('h', 'htol', 'azmax', 'mta', 'mta_margin')
ONLY_PAPER = ('hlo', 'hhi')


def _fmt(v, decimals):
    return f'{v:,.{decimals}f}'


class _Spin(QDoubleSpinBox):
    """Ignores the mouse wheel until it is clicked, so that scrolling the sidebar over it does not
    change the setting."""

    def __init__(self):
        super().__init__()
        self.setFocusPolicy(Qt.StrongFocus)

    def wheelEvent(self, e):
        if self.hasFocus():
            super().wheelEvent(e)
        else:
            e.ignore()


class SettingsPanel(QWidget):
    """All planner settings in collapsible sections. Every row has a button that shows the
    default and puts it back; it is off while the value is the default."""
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._default = Params()
        self.fields, self.resets, self._labels, self.sections = {}, {}, {}, {}
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)
        self.lbl_state = QLabel()
        self.lbl_state.setWordWrap(True)
        v.addWidget(self.lbl_state)
        for title, rows in SECTIONS:
            sec = CollapsibleSection(title)
            form = QFormLayout()
            form.setContentsMargins(0, 2, 0, 4)
            form.setRowWrapPolicy(QFormLayout.WrapAllRows)
            form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
            for row in rows:
                self._add_row(form, *row)
            sec.set_content_layout(form)
            self.sections[title] = sec
            v.addWidget(sec)
        self.sections['Survey targets'].set_expanded(True)
        self.sections['Lift'].set_expanded(True)
        self.btn_reset = QPushButton('Reset all to defaults')
        self.btn_reset.clicked.connect(self.reset_all)
        v.addWidget(self.btn_reset)
        self._refresh()

    def _add_row(self, form, name, lo, hi, decimals, step, tip):
        default = getattr(self._default, name)
        if name in SWITCHES:
            w = QCheckBox(LABELS[name])
            w.setChecked(bool(default))
            w.toggled.connect(self._refresh)
            shown = 'on' if default else 'off'
        else:
            w = _Spin()
            w.setDecimals(decimals)
            w.setRange(lo, hi)
            w.setSingleStep(step)
            w.setGroupSeparatorShown(True)
            w.setValue(default)
            w.setKeyboardTracking(False)
            w.setMinimumWidth(80)
            w.valueChanged.connect(self._refresh)
            shown = _fmt(default, decimals)
        w.setToolTip(f'{tip}\nDefault: {shown}')
        b = QToolButton()
        b.setText(f'↺ {shown}')
        b.setToolTip(f'Back to the default ({shown})')
        b.clicked.connect(lambda _=False, n=name: self.set_value(n, getattr(self._default, n)))
        box = QWidget()
        h = QHBoxLayout(box)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(4)
        h.addWidget(w, 1)
        h.addWidget(b)
        if name in SWITCHES:
            form.addRow(box)
        else:
            lab = QLabel(LABELS[name])
            lab.setToolTip(w.toolTip())
            self._labels[name] = lab
            form.addRow(lab, box)
        self.fields[name], self.resets[name] = w, b

    # ---------------------------------------------------------------- values
    def value(self, name):
        w = self.fields[name]
        return float(w.isChecked()) if name in SWITCHES else float(w.value())

    def set_value(self, name, v):
        w = self.fields[name]
        w.setChecked(bool(v)) if name in SWITCHES else w.setValue(float(v))

    def params(self):
        return Params(**{n: self.value(n) for n in self.fields})

    def set_params(self, p):
        for n in self.fields:
            self.set_value(n, getattr(p, n))

    def reset_all(self):
        self.set_params(self._default)

    def is_default(self, name):
        return abs(self.value(name) - getattr(self._default, name)) < 1e-9

    @staticmethod
    def _speed(p):
        """Step 1's line speed: at the desired height, or in Paper C's lift at the AGL ceiling."""
        return design_speed(replace(p, hhi=p.h) if p.calm else p)

    def problems(self):
        """Why these settings cannot be planned with (empty = fine)."""
        p = self.params()
        out = problems(p)
        d = self._speed(p)
        if not d['feasible']:
            out.append(f"The density target needs {d['vstar']:.1f} m/s, below the minimum speed. "
                       'Raise the pulse rate, or lower the target, the height or the minimum speed.')
        return out

    def _refresh(self, *_):
        n = 0
        on = self.fields['calm'].isChecked()
        for name in ONLY_CALM + ONLY_PAPER:
            self.fields[name].setEnabled(on == (name in ONLY_CALM))
        for name, b in self.resets.items():
            same = self.is_default(name)
            n += not same
            b.setEnabled(not same)
            if name in self._labels:
                self._labels[name].setStyleSheet('' if same else 'font-weight:700;')
        self.btn_reset.setEnabled(n > 0)
        bad = self.problems()
        if bad:
            self.lbl_state.setText('⚠ ' + ' '.join(bad))
            self.lbl_state.setStyleSheet('color:#e7a8a2;')
        else:
            d = self._speed(self.params())
            self.lbl_state.setText(f"Line speed up to {d['v']:.1f} m/s" + (
                f' · {n} changed' if n else ' · all defaults'))
            self.lbl_state.setStyleSheet('color:#8b96a3;')
        self.changed.emit()

    # ---------------------------------------------------------------- storage
    def save(self, store):
        """Keep the values that differ from the defaults, so that better defaults in a later
        version still reach everyone who never touched them."""
        for name in self.fields:
            if self.is_default(name):
                store.remove(f'paperc/{name}')
            else:
                store.setValue(f'paperc/{name}', self.value(name))

    def load(self, store):
        for name in self.fields:
            v = store.value(f'paperc/{name}')
            if v is not None:
                try:
                    self.set_value(name, float(v))
                except (TypeError, ValueError):
                    pass


def expand_all(panel, on):
    for sec in panel.sections.values():
        sec.set_expanded(on)
