"""Planner parameters. Defaults follow Paper C, Table 1 (lidar_plan_engineering.pdf),
plus the original sortie values (transit clearance 50 m, endurance 30 min, reserve 30%)."""
from dataclasses import dataclass, asdict, fields
import math


@dataclass
class Params:
    # sensor (RIEGL VUX-120-23 at 600 kHz)
    fp: float = 600_000.0        # pulse rate [Hz]
    fov_deg: float = 100.0       # full scan angle 2*alpha [deg]
    rmax: float = 400.0          # max range at this pulse rate [m]
    # survey targets
    rho: float = 250.0           # density target per surface m^2
    hlo: float = 85.0            # AGL floor (hard) [m]
    hhi: float = 115.0           # AGL ceiling (soft) [m]
    omega: float = 0.20          # minimum side overlap
    qstar: float = 0.98          # share of cells between two lines that must reach rho at vmin
    # vehicle (multirotor)
    vmin: float = 7.0
    vmax: float = 10.0
    wup: float = 2.5             # fixed climb rate [m/s]
    wdn: float = 1.5             # fixed descent rate [m/s]
    rt: float = 60.0             # turn radius [m]
    # missions
    K: float = 300.0             # scanning time per mission, turns included [s]
    dc: float = 50.0             # repeat at a mid-line cut [m]
    lref: float = 400.0          # strip quality reference length [m]
    lhard: float = 100.0         # no partial strip shorter than this [m]
    lamM: float = 0.1            # mission weight (0.1 = quality first)
    cut_step: float = 10.0       # candidate cut spacing [m]
    # design knobs
    lam: float = 200.0           # contour smoothing length [m]
    rmin: float = 200.0          # minimum radius of curvature of a line [m]
    Lmin: float = 40.0           # pit tolerance (ceiling closing window) [m]
    runout: float = 30.0         # run-out past coverage need [m]
    du: float = 2.5              # profile sample step [m]
    grid: float = 10.0           # internal terrain grid [m]
    dens_cell: float = 5.0       # density check cell [m]
    # sortie
    transit_speed: float = 12.0
    transit_clear: float = 50.0
    takeoff_climb: float = 50.0
    endurance_min: float = 30.0
    reserve: float = 0.30
    imu_run: float = 30.0        # straight IMU run before and after each scan window [m]
    # terrain split and side valleys (off = one family of lines, as in Paper C)
    regions: float = 0.0         # 1 = split the polygon where the terrain turns
    region_cost: float = 1.0     # cost of a border between regions; higher = fewer regions
    corridors: float = 0.0       # 1 = own line along side valleys that the lines cross
    cor_depth: float = 30.0      # a side valley is at least this deep [m]
    cor_angle: float = 40.0      # and crosses the lines at least at this angle [deg]

    @property
    def alpha(self):
        return math.radians(self.fov_deg / 2.0)

    @property
    def h0(self):
        return 0.5 * (self.hlo + self.hhi)

    @property
    def s0(self):
        return 2.0 * self.h0 * math.tan(self.alpha) * (1.0 - self.omega)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        return cls(**{k: float(v) for k, v in (d or {}).items() if k in names and v is not None and v != ""})


def problems(p):
    """Settings that cannot work together, as short sentences (empty = fine)."""
    out = []
    if p.hlo >= p.hhi:
        out.append("The AGL floor must be below the AGL ceiling.")
    if p.vmin > p.vmax:
        out.append("The minimum speed must not be above the maximum speed.")
    if p.lhard + p.dc >= p.K * p.vmin:
        out.append("The scan time is too short for the shortest strip plus the cut overlap.")
    if p.runout < 0 or p.du <= 0 or p.grid <= 0 or p.dens_cell <= 0:
        out.append("Steps and grid sizes must be positive.")
    return out


LABELS = {
    "fp": "Pulse rate [Hz]", "fov_deg": "Full scan angle [deg]", "rmax": "Max range [m]",
    "rho": "Density target [pts/m²]", "hlo": "AGL floor [m]", "hhi": "AGL ceiling [m]",
    "omega": "Side overlap (0–0.5)", "qstar": "Density share between lines",
    "vmin": "Min speed [m/s]", "vmax": "Max speed [m/s]", "wup": "Climb rate [m/s]", "wdn": "Descent rate [m/s]",
    "rt": "Turn radius [m]", "K": "Scan time per mission K [s]", "dc": "Cut overlap Δc [m]",
    "lref": "Strip reference length [m]", "lhard": "Shortest partial strip [m]", "lamM": "Mission weight λM",
    "cut_step": "Cut candidate step [m]", "lam": "Contour smoothing λ [m]", "rmin": "Min line radius [m]",
    "Lmin": "Pit tolerance [m]", "runout": "Line run-out [m]", "du": "Profile step [m]", "grid": "Terrain grid [m]",
    "dens_cell": "Density cell [m]", "transit_speed": "Transit speed [m/s]", "transit_clear": "Transit clearance [m]",
    "takeoff_climb": "Vertical take-off [m]", "endurance_min": "Endurance [min]", "reserve": "Reserve (0–1)",
    "imu_run": "IMU straight run [m]",
    "regions": "Split into terrain regions", "region_cost": "Region border cost",
    "corridors": "Fly along side valleys", "cor_depth": "Side valley depth [m]",
    "cor_angle": "Side valley crossing angle [deg]",
}
