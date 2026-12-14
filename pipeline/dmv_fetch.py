"""
dmv_fetch.py - shared model-data pipeline for the DMV composite snowfall contest (winter 2026-27).

Neutral by design: it downloads and prepares model output identically for all four methods
(mean, median, Claude's sealed blend, the Claude+Gemini blend). It contains no blend weights.

For each model run it produces, on the common 0.05-degree DMV grid and 3-hour steps:
    snow, sleet, fzra, rain   liquid-equivalent inches per step (split by the model's own p-type)
    tmax_k                    warmest temperature from the surface to 500 hPa (for Kuchera)
and, for ECMWF AIFS (typed later with Bourgouin by the blend scripts):
    qpf_total, t2m_k, psfc_hpa, t_levels_k
Runs are saved as NetCDF and can be loaded back as snow_blend.ModelRun objects.

Lines marked VERIFY are file/field details that could not be tested against live servers
when this was written. Check them on the first real run (see check_model()).
"""
from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.spatial import Delaunay

MM_PER_IN = 25.4
T0 = 273.15
P_LEVELS = [1000, 925, 850, 700, 500]          # hPa; common to every model

# ECMWF ptype codes -> (snow, sleet, fzra, rain) fractions
ECMWF_PTYPE = {1: (0, 0, 0, 1), 3: (0, 0, 1, 0), 5: (1, 0, 0, 0), 6: (1, 0, 0, 0),
               7: (0.5, 0, 0, 0.5), 8: (0, 1, 0, 0), 12: (0, 0, 1, 0)}


# --------------------------------------------------------------------------- grid
@dataclass
class Grid:
    lat_min: float = 37.5
    lat_max: float = 40.0
    lon_min: float = -79.5
    lon_max: float = -75.5
    d: float = 0.05

    @property
    def lats(self):
        return np.round(np.arange(self.lat_min, self.lat_max + self.d / 2, self.d), 4)

    @property
    def lons(self):
        return np.round(np.arange(self.lon_min, self.lon_max + self.d / 2, self.d), 4)

    @classmethod
    def from_settings(cls, dom: dict) -> "Grid":
        return cls(dom["lat_min"], dom["lat_max"], dom["lon_min"], dom["lon_max"], dom["grid_spacing_deg"])


class Regridder:
    """Source grid (any shape, lat/lon given per point) -> target Grid.
    Precipitation: box average when the source is finer than the target (approximately
    conservative), otherwise linear. State fields (temperature, pressure): linear."""

    def __init__(self, src_lat, src_lon, grid: Grid, pad=0.6):
        lat, lon = np.asarray(src_lat), np.asarray(src_lon)
        if lat.ndim == 1 and lon.ndim == 1:
            lon, lat = np.meshgrid(lon, lat)
        lon = ((lon + 180) % 360) - 180
        self.shape = lat.shape
        box = ((lat >= grid.lat_min - pad) & (lat <= grid.lat_max + pad)
               & (lon >= grid.lon_min - pad) & (lon <= grid.lon_max + pad))
        if not box.any():
            raise ValueError("source grid does not cover the DMV domain")
        self.mask = box
        self.pts = np.column_stack([lat[box], lon[box]])
        self.grid = grid
        self.tlat, self.tlon = np.meshgrid(grid.lats, grid.lons, indexing="ij")
        self.tri = Delaunay(self.pts)
        # source spacing estimate (degrees) from nearest-neighbour distances
        from scipy.spatial import cKDTree
        dd, _ = cKDTree(self.pts).query(self.pts[: min(len(self.pts), 5000)], k=2)
        self.src_dx = float(np.median(dd[:, 1]))
        iy = np.floor((self.pts[:, 0] - grid.lat_min) / grid.d + 0.5).astype(int)
        ix = np.floor((self.pts[:, 1] - grid.lon_min) / grid.d + 0.5).astype(int)
        ny, nx = len(grid.lats), len(grid.lons)
        ok = (iy >= 0) & (iy < ny) & (ix >= 0) & (ix < nx)
        self.bin_ok, self.bin_idx, self.nbins = ok, iy[ok] * nx + ix[ok], ny * nx
        self.counts = np.bincount(self.bin_idx, minlength=self.nbins)

    def _linear(self, v):
        out = LinearNDInterpolator(self.tri, v)(self.tlat, self.tlon)
        if np.isnan(out).any():
            near = NearestNDInterpolator(self.pts, v)(self.tlat, self.tlon)
            out = np.where(np.isnan(out), near, out)
        return out

    def __call__(self, field2d, kind="state"):
        v = np.asarray(field2d, dtype=float).reshape(self.shape)[self.mask]
        if kind == "nearest":                                   # categorical fields (precip type codes)
            if not hasattr(self, "_near_idx"):
                from scipy.spatial import cKDTree
                _, self._near_idx = cKDTree(self.pts).query(np.column_stack([self.tlat.ravel(), self.tlon.ravel()]))
            return v[self._near_idx].reshape(self.tlat.shape)
        v = np.where(np.isfinite(v), v, 0.0 if kind == "precip" else np.nan)
        if kind == "precip" and self.src_dx < 0.8 * self.grid.d:
            sums = np.bincount(self.bin_idx, weights=v[self.bin_ok], minlength=self.nbins)
            box = np.where(self.counts > 0, sums / np.maximum(self.counts, 1), np.nan)
            box = box.reshape(self.tlat.shape)
            return np.where(np.isnan(box), self._linear(v), box)
        return self._linear(v)


# ----------------------------------------------------------------- model registry
@dataclass
class ModelSpec:
    name: str
    herbie_model: str
    cycles: tuple
    max_lead: callable          # init hour -> forecast length (h)
    out_step: callable          # forecast hour -> native output interval (h) for precip
    family: str                 # "noaa" | "ecmwf" | "msc"
    precip_product: str | None = None
    temp_product: str | None = None
    ptype: str = "native"       # "native" | "bourgouin" (AIFS)
    sfc_product: str | None = None   # file with 2 m temperature and surface pressure, if not temp_product
    notes: str = ""
    extra: dict = field(default_factory=dict)


MODELS = {
    "gfs": ModelSpec("gfs", "gfs", (0, 6, 12, 18), lambda h: 384, lambda f: 3,
                     "noaa", "pgrb2.0p25", "pgrb2.0p25"),
    "hrrr": ModelSpec("hrrr", "hrrr", tuple(range(24)), lambda h: 48 if h % 6 == 0 else 18, lambda f: 1,
                      "noaa", "sfc", "sfc",
                      notes="wrfsfc holds TMP at 1000/925/850/700/500 mb"),
    "rrfs": ModelSpec("rrfs", "rrfs", tuple(range(24)), lambda h: 84 if h % 6 == 0 else 18, lambda f: 1,
                      "noaa", "2dfld", "prslev", sfc_product="2dfld",
                      notes="operational since 2026-11-03; levels in prslev, surface fields in 2dfld (checked live 2026-12-07)"),
    "ecmwf_ifs": ModelSpec("ecmwf_ifs", "ifs", (0, 6, 12, 18),
                           lambda h: 360 if h in (0, 12) else 144,      # VERIFY 06/18Z length
                           lambda f: 3 if f <= 144 else 6, "ecmwf", "oper", "oper",
                           extra={"resolution": "0p25"}),
    "ecmwf_aifs": ModelSpec("ecmwf_aifs", "aifs", (0, 6, 12, 18), lambda h: 360, lambda f: 6,
                            "ecmwf", "oper", "oper", ptype="bourgouin"),
    "cmc_gdps": ModelSpec("cmc_gdps", "gdps", (0, 12), lambda h: 240, lambda f: 3, "msc",
                          notes="MSC Datamart keeps only ~24 h of runs: archive live"),
    "rgem": ModelSpec("rgem", "rdps", (0, 6, 12, 18), lambda h: 84 if h in (0, 12) else 54, lambda f: 3, "msc",
                      notes="VERIFY: precip variable names assumed same as GDPS; ~24 h retention"),
}


# --------------------------------------------------------------- herbie helpers
def _herbie(spec: ModelSpec, init, fxx, product=None, **kw):
    from herbie import Herbie
    args = dict(model=spec.herbie_model, fxx=fxx, verbose=False, **spec.extra, **kw)
    if product:
        args["product"] = product
    return Herbie(init, **args)


def _first_var(ds):
    if isinstance(ds, list):
        ds = ds[0]
    name = [v for v in ds.data_vars if v not in ("gribfile_projection",)][0]
    return ds, ds[name]


def _read(H, search, with_units=False, attempts=3, wait_s=20):
    """Read one field. Retries a failed download (a missing file or a server error) a few times,
    waiting a little longer each time, before giving up."""
    import time
    for k in range(attempts):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ds = H.xarray(search, remove_grib=True)
            break
        except (FileNotFoundError, OSError, ValueError, EOFError) as e:
            if k == attempts - 1:
                raise
            print(f"  retrying after {type(e).__name__}: {str(e)[:120]}", flush=True)
            time.sleep(wait_s * (k + 1))
    ds, da = _first_var(ds)
    lat, lon = ds["latitude"].values, ds["longitude"].values
    out = (np.squeeze(da.values).astype(float), lat, lon)
    return out + (str(da.attrs.get("units", da.attrs.get("GRIB_units", ""))),) if with_units else out


def precip_to_inches(values, units):
    """Accumulated precipitation in metres (ECMWF IFS) or kg m-2 = mm (most others) -> inches."""
    u = units.replace(" ", "").lower()
    if u in ("m", "metre", "meter", "metres", "meters"):
        return values * 1000 / MM_PER_IN
    if u in ("kgm**-2", "kgm-2", "mm", "kg/m2", "kgm^-2"):
        return values / MM_PER_IN
    raise ValueError(f"unexpected precipitation units {units!r}")


def _inventory(H, search):
    try:
        return H.inventory(search)
    except Exception:
        return None


_ACC = re.compile(r"(\d+)-(\d+) (hour|day) acc")


def _acc_messages(H, var="APCP"):
    """[(start_h, end_h, search_string)] for accumulation messages of var in this file."""
    inv = _inventory(H, f":{var}:surface:")
    out = []
    if inv is None:
        return out
    for s in inv["search_this"]:
        m = _ACC.search(s)
        if m:
            k = 24 if m.group(3) == "day" else 1
            out.append((int(m.group(1)) * k, int(m.group(2)) * k, s))
    return out


# -------------------------------------------------- native precip + p-type per model
def _noaa_precip_types(spec, init, hours, reg_cache):
    """Per native interval (a, b]: per-type liquid inches, split on the native grid by the
    categorical flags at hour b, then regridded. Returns {b: (snow, sleet, fzra, rain)}."""
    totals, prev_field, out = {0: None}, {}, {}
    for b in hours:
        H = _herbie(spec, init, b, spec.precip_product)
        msgs = sorted(_acc_messages(H), key=lambda m: m[1] - m[0])
        val = None
        for a, e, s in msgs:
            if e == b and a in totals:
                f, lat, lon = _read(H, re.escape(s))
                base = 0.0 if totals[a] is None else totals[a]
                val = base + f / MM_PER_IN
                break
        if val is None:
            raise RuntimeError(f"{spec.name} {init:%Y%m%d%H} f{b:03d}: no usable APCP message")
        totals[b] = val
        a = max(h for h in totals if h < b)
        inc = np.clip(val - (0.0 if totals[a] is None else totals[a]), 0, None)
        flags = []
        for v in ("CSNOW", "CICEP", "CFRZR", "CRAIN"):
            inv = _inventory(H, f":{v}:surface:")
            rows = [] if inv is None else [s for s in inv["search_this"] if "ave" not in s] or list(inv["search_this"])
            flags.append(_read(H, re.escape(rows[0]))[0] if rows else np.zeros_like(inc))
        t2m = _read(H, r":TMP:2 m above ground:")[0]
        fl = np.stack(flags).clip(0, 1)
        n = fl.sum(0)
        frac = np.where(n > 0, fl / np.where(n > 0, n, 1), 0.0)
        none = n == 0                                          # precip but no flag: fall back on 2 m temp
        frac[0] = np.where(none & (t2m <= T0), 1.0, frac[0])
        frac[3] = np.where(none & (t2m > T0), 1.0, frac[3])
        reg = reg_cache.setdefault(spec.name, Regridder(lat, lon, reg_cache["grid"]))
        out[b] = tuple(reg(inc * frac[i], "precip") for i in range(4))
    return out


def _ecmwf_precip_types(spec, init, hours, reg_cache):
    """IFS: tp (m, accumulated from init) split by instantaneous ptype at the interval end.
    AIFS: total only (typed later with Bourgouin). Returns {b: tuple}."""
    out, last = {}, None
    for b in hours:
        H = _herbie(spec, init, b, spec.precip_product)
        tp, lat, lon, units = _read(H, r":tp:", with_units=True)
        tp = precip_to_inches(tp, units)
        inc = np.clip(tp - (0 if last is None else last), 0, None)
        last = tp
        reg = reg_cache.setdefault(spec.name, Regridder(lat, lon, reg_cache["grid"]))
        if spec.ptype == "bourgouin":
            out[b] = (reg(inc, "precip"),)
            continue
        try:
            pt = np.rint(_read(H, r":ptype:")[0]).astype(int)       # VERIFY ptype in open data
        except Exception:
            pt = np.full(inc.shape, -1)
        t2m = _read(H, r":2t:")[0]
        frac = np.zeros((4,) + inc.shape)
        for code, fr in ECMWF_PTYPE.items():
            for i in range(4):
                frac[i] = np.where(pt == code, fr[i], frac[i])
        none = frac.sum(0) == 0
        frac[0] = np.where(none & (t2m <= T0), 1.0, frac[0])
        frac[3] = np.where(none & (t2m > T0), 1.0, frac[3])
        out[b] = tuple(reg(inc * frac[i], "precip") for i in range(4))
    return out


def _msc_precip_types(spec, init, hours, reg_cache):
    """GDPS/RDPS: total Precip-Accum split by the per-type accumulations' share of each interval."""
    names = ("Snow-Accum", "IcePellets-Accum", "FreezingRain-Accum", "Rain-Accum")   # VERIFY for RDPS
    out, last_tot, last_typ = {}, None, None
    for b in hours:
        tot, lat, lon = _read(_herbie(spec, init, b, variable="Precip-Accum", level="Sfc"), None)
        typ = np.stack([_read(_herbie(spec, init, b, variable=n, level="Sfc"), None)[0] for n in names])
        inc = np.clip(tot - (0 if last_tot is None else last_tot), 0, None) / MM_PER_IN
        dtyp = np.clip(typ - (0 if last_typ is None else last_typ), 0, None)
        last_tot, last_typ = tot, typ
        s = dtyp.sum(0)
        frac = np.where(s > 0, dtyp / np.where(s > 0, s, 1), 0.0)
        frac[3] = np.where(s == 0, 1.0, frac[3])           # untyped precip counts as rain
        reg = reg_cache.setdefault(spec.name, Regridder(lat, lon, reg_cache["grid"]))
        out[b] = tuple(reg(inc * frac[i], "precip") for i in range(4))
    return out


# ------------------------------------------------------------------ temperatures
def _temps(spec, init, fxx, reg_cache):
    """Regridded (t2m_k, psfc_hpa, t_levels_k[L]) at forecast hour fxx."""
    key = spec.name + "_t"
    if spec.family == "noaa":
        H = _herbie(spec, init, fxx, spec.temp_product)
        Hs = _herbie(spec, init, fxx, spec.sfc_product) if spec.sfc_product else H
        t2m, lat, lon = _read(Hs, r":TMP:2 m above ground:")
        ps = _read(Hs, r":PRES:surface:")[0] / 100
        lev = [_read(H, rf":TMP:{p} mb:")[0] for p in P_LEVELS]
    elif spec.family == "ecmwf":
        H = _herbie(spec, init, fxx, spec.temp_product)
        t2m, lat, lon = _read(H, r":2t:")
        ps = _read(H, r":sp:")[0] / 100
        lev = [_read(H, rf":t:{p}:")[0] for p in P_LEVELS]
    else:
        g = lambda v, lv: _read(_herbie(spec, init, fxx, variable=v, level=lv), None)
        t2m, lat, lon = g("AirTemp", "AGL-2m")
        ps = g("Pressure", "Sfc")[0] / 100
        lev = [g("AirTemp", f"IsbL-{p:04d}")[0] for p in P_LEVELS]
        t2m = t2m + T0 if np.nanmean(t2m) < 150 else t2m              # MSC may publish degC
        lev = [x + T0 if np.nanmean(x) < 150 else x for x in lev]
        ps = ps if np.nanmean(ps) > 300 else ps * 10                   # kPa -> hPa guard
    reg = reg_cache.setdefault(key, Regridder(lat, lon, reg_cache["grid"]))
    return reg(t2m), reg(ps), np.stack([reg(x) for x in lev])


def tmax_column(t2m, psfc, t_levels, p_levels=P_LEVELS):
    """Warmest temperature from the surface to 500 hPa; levels below ground are ignored."""
    p = np.asarray(p_levels, float)[:, None, None]
    above = (p < psfc[None]) & (p >= 500)
    lev = np.where(above, t_levels, -np.inf)
    return np.maximum(t2m, lev.max(0))


# ------------------------------------------------------------- time handling
def to_3h_steps(native: dict, init, step_ends, max_lead):
    """native {b: tuple of 2-D per-type increments over (prev_b, b]} -> (K, T, Y, X) per 3-h step.
    Cumulative totals are interpolated linearly in time, so a 6-h accumulation is split evenly
    across its two 3-h steps (agreed rule). Steps beyond the run's range are NaN."""
    hrs = sorted(native)
    K = len(native[hrs[0]])
    shp = native[hrs[0]][0].shape
    cum_h = [0] + hrs
    cum = [np.zeros((K,) + shp)]
    for h in hrs:
        cum.append(cum[-1] + np.stack(native[h]))
    cum = np.stack(cum)                                           # (H+1, K, Y, X)
    out = np.full((K, len(step_ends)) + shp, np.nan)
    def at(h):
        if h <= 0:
            return cum[0]
        j = np.searchsorted(cum_h, h)
        if j < len(cum_h) and cum_h[j] == h:
            return cum[j]
        h0, h1 = cum_h[j - 1], cum_h[j]
        w = (h - h0) / (h1 - h0)
        return (1 - w) * cum[j - 1] + w * cum[j]
    for i, t in enumerate(step_ends):
        b = (t - init).total_seconds() / 3600
        a = b - 3
        if b > min(max_lead, cum_h[-1]) or b <= 0:
            continue
        out[:, i] = np.clip(at(b) - at(max(a, 0)), 0, None)
    return out


# ------------------------------------------------------------------ main entry
def native_hours(spec, init, step_ends):
    """Native output hours from the first step through the end of the window (or the run)."""
    lead = spec.max_lead(init.hour)
    last = min(lead, int((step_ends[-1] - init).total_seconds() // 3600))
    hrs, h = [], 0
    while h < last:
        h = min(h + spec.out_step(h + 1), lead)
        hrs.append(h)
    return hrs, lead


def fetch_run(model: str, init: datetime, step_ends: list, grid: Grid, latency_h: float = 0.0):
    """Download and prepare one model run. Returns an xarray.Dataset on the DMV grid."""
    spec = MODELS[model]
    cache = {"grid": grid}
    hrs, lead = native_hours(spec, init, step_ends)
    fn = {"noaa": _noaa_precip_types, "ecmwf": _ecmwf_precip_types, "msc": _msc_precip_types}[spec.family]
    native = fn(spec, init, hrs, cache)
    steps = to_3h_steps(native, init, step_ends, lead)
    T = len(step_ends)
    Y, X = len(grid.lats), len(grid.lons)
    t2m = np.full((T, Y, X), np.nan); ps = t2m.copy(); tl = np.full((T, len(P_LEVELS), Y, X), np.nan)
    temp_step = 6 if spec.out_step(1) == 6 else 3
    for i, t in enumerate(step_ends):
        f = (t - init).total_seconds() / 3600
        if 0 < f <= lead:
            if f % temp_step == 0:
                t2m[i], ps[i], tl[i] = _temps(spec, init, int(f), cache)
    if temp_step == 6:                                               # fill the 3-h midpoints
        for i in range(T):
            if np.isnan(t2m[i]).all() and 0 < i < T - 1 and not np.isnan(t2m[i - 1]).all() \
                    and not np.isnan(t2m[i + 1]).all():
                for arr in (t2m, ps, tl):
                    arr[i] = (arr[i - 1] + arr[i + 1]) / 2
    tmax = np.full((T, Y, X), np.nan)
    for i in range(T):
        if not np.isnan(t2m[i]).all():
            tmax[i] = tmax_column(t2m[i], ps[i], tl[i])
    return make_dataset(model, init, lead, latency_h, step_ends, grid, steps, tmax, t2m, ps, tl,
                        spec.ptype == "bourgouin")


def make_dataset(model, init, lead, latency_h, step_ends, grid, steps, tmax, t2m, ps, tl, bourgouin):
    dims = ("time", "lat", "lon")
    coords = {"time": np.array(step_ends, dtype="datetime64[ns]"), "lat": grid.lats, "lon": grid.lons}
    data = {"tmax_k": (dims, tmax)}
    if bourgouin:
        data.update(qpf_total=(dims, steps[0]), t2m_k=(dims, t2m), psfc_hpa=(dims, ps),
                    t_levels_k=(("time", "level", "lat", "lon"), tl))
        coords["level"] = np.array(P_LEVELS, float)
    else:
        for k, n in enumerate(("snow", "sleet", "fzra", "rain")):
            data[n] = (dims, steps[k])
    ds = xr.Dataset(data, coords=coords)
    ds.attrs.update(model=model, init=init.isoformat(), max_lead_h=int(lead),
                    complete=(init + timedelta(hours=latency_h)).isoformat(),
                    units_precip="liquid-equivalent inches per 3-h step")
    return ds


def run_path(out_dir, model, init):
    return Path(out_dir) / f"{model}_{init:%Y%m%d%H}.nc"


def to_modelrun(ds, ModelRun):
    """xarray Dataset (from fetch_run or a saved .nc) -> snow_blend.ModelRun."""
    g = lambda n: ds[n].values if n in ds else None
    return ModelRun(model=ds.attrs["model"], init=datetime.fromisoformat(ds.attrs["init"]),
                    complete=datetime.fromisoformat(ds.attrs["complete"]),
                    max_lead_h=int(ds.attrs["max_lead_h"]),
                    snow=g("snow"), sleet=g("sleet"), fzra=g("fzra"), rain=g("rain"), tmax_k=g("tmax_k"),
                    qpf_total=g("qpf_total"), t2m_k=g("t2m_k"), psfc_hpa=g("psfc_hpa"),
                    p_levels_hpa=ds["level"].values if "level" in ds else None,
                    t_levels_k=g("t_levels_k"))


# ---------------------------------------------------------------- run choice
def candidate_inits(model, lock, latency_h, n_runs=2):
    """The n newest long-range cycles complete by the lock (long-range = reaches >= 48 h)."""
    spec = MODELS[model]
    t = lock.replace(minute=0, second=0, microsecond=0)
    out = []
    for k in range(0, 24 * 3):
        init = t - timedelta(hours=k)
        if init.hour in spec.cycles and spec.max_lead(init.hour) >= 48 \
                and init + timedelta(hours=latency_h) <= lock:
            out.append(init)
            if len(out) == n_runs:
                break
    return out


def step_end_times(onset, before_h=12, after_h=72, step_h=3):
    """3-hour step end times covering onset - before_h to onset + after_h. Steps end on 00/03/06/...Z,
    the hours every model writes output, so temperatures are read directly, not interpolated."""
    start = (onset - timedelta(hours=before_h)).replace(minute=0, second=0, microsecond=0)
    start -= timedelta(hours=start.hour % step_h)
    end = onset + timedelta(hours=after_h)
    n = math.ceil((end - start).total_seconds() / 3600 / step_h)
    return [start + timedelta(hours=step_h * (i + 1)) for i in range(n)]


# ------------------------------------------------------------- NBM benchmark
def fetch_nbm_snow(init, step_ends, grid):
    """NBM storm-total snowfall (inches) over the window, from its 6-h ASNOW buckets.  VERIFY."""
    from herbie import Herbie
    first = int((step_ends[0] - init).total_seconds() // 3600) - 3
    last = int((step_ends[-1] - init).total_seconds() // 3600)
    total, reg = None, None
    for b in range(6, last + 6, 6):
        H = Herbie(init, model="nbm", product="co", fxx=b, verbose=False)
        inv = H.inventory(r":ASNOW:surface:")
        rows = [s for s in inv["search_this"] if re.search(rf"{b-6}-{b} hour acc", s)]
        if not rows or b <= first:
            continue
        f, lat, lon = _read(H, re.escape(rows[0]))
        reg = reg or Regridder(lat, lon, grid)
        v = reg(f * 39.3701, "precip")                               # m -> in
        total = v if total is None else total + v
    return total


# ------------------------------------------------- Methods 1 & 2 (no weights)
def kuchera(tmax_k, lo=6, hi=18, t_ref=271.16):
    r = np.where(tmax_k > t_ref, 12 + 2 * (t_ref - tmax_k), 12 + (t_ref - tmax_k))
    return np.clip(r, lo, hi)


def model_snowfall(ds, count_sleet=False):
    """One model's storm-total snowfall (in): snow SWE x its own Kuchera ratio, per step.
    AIFS (untyped): precip counts as snow where the column is at or below freezing."""
    R = kuchera(np.nan_to_num(ds["tmax_k"].values, nan=T0))
    if "snow" in ds:
        snow = np.nan_to_num(ds["snow"].values)
        sleet = np.nan_to_num(ds["sleet"].values)
    else:
        q = np.nan_to_num(ds["qpf_total"].values)
        snow = np.where(np.nan_to_num(ds["tmax_k"].values, nan=999) <= T0, q, 0.0)
        sleet = np.zeros_like(q)
    s = (snow * R).sum(0)
    return s + (sleet * 3).sum(0) if count_sleet else s


def mean_and_median(totals: dict):
    stack = np.stack(list(totals.values()))
    return stack.mean(0), np.median(stack, 0)


def _qpf(ds):
    if "snow" in ds:
        return sum(ds[n].values for n in ("snow", "sleet", "fzra", "rain"))
    return ds["qpf_total"].values


def coverage_ok(ds, steps=None):
    """True if the run has output at every step in `steps` (boolean mask; default: all)."""
    have = ~np.isnan(_qpf(ds)).all(axis=(1, 2))
    return bool(have[steps].all()) if steps is not None else bool(have.all())


def wet_steps(datasets: dict, threshold_in=0.01):
    """Steps when it is precipitating somewhere in the domain, judged from the runs that cover
    the whole window (normally the global models): domain-max of their mean QPF >= threshold."""
    full = [_qpf(d) for d in datasets.values() if coverage_ok(d)]
    if not full:
        return None
    return np.nanmax(np.nanmean(np.stack(full), 0), axis=(1, 2)) >= threshold_in


def methods_1_2(datasets: dict, require_full_coverage=True, count_sleet=False):
    """Method 1 (mean) and Method 2 (median) of per-model snowfall at every grid point.
    By default a model is included only if it has output for every step when precipitation is
    falling, so a run that stops before the storm ends (often HRRR) does not drag totals down.
    Returns (mean, median, models_used)."""
    wet = wet_steps(datasets)
    used = {m: d for m, d in datasets.items()
            if not require_full_coverage or coverage_ok(d, wet)}
    if not used:
        raise ValueError("no model covers the storm; set require_full_coverage=False")
    mean, med = mean_and_median({m: model_snowfall(d, count_sleet) for m, d in used.items()})
    return mean, med, sorted(used)


# ------------------------------------------------------------- outputs
DEFAULT_BINS = [0.1, 1, 2, 3, 4, 6, 8, 10, 12, 18, 24, 99]


def to_geojson(field2d, grid: Grid, bins=DEFAULT_BINS, name="composite"):
    """Filled snowfall bands as GeoJSON polygons (one feature per band) for the map editor."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    cs = ax.contourf(grid.lons, grid.lats, np.nan_to_num(field2d), levels=bins)
    from functools import reduce
    from shapely.geometry import Polygon, mapping
    feats = []
    for k, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        rings = [Polygon(r).buffer(0) for r in cs.get_paths()[k].to_polygons() if len(r) >= 4]
        rings = [r for r in rings if not r.is_empty]
        if not rings:
            continue
        geom = reduce(lambda a, b: a.symmetric_difference(b), rings)   # even-odd fill keeps holes
        geom = geom.simplify(0.005, preserve_topology=True)
        feats.append({"type": "Feature",
                      "properties": {"name": name, "min_in": lo, "max_in": None if hi >= 99 else hi,
                                     "label": f'{lo:g}"+' if hi >= 99 else f'{lo:g}-{hi:g}"'},
                      "geometry": mapping(geom)})
    plt.close(fig)
    return {"type": "FeatureCollection", "features": feats}


def plot_map(field2d, grid: Grid, title, bins=DEFAULT_BINS, ax=None):
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm
    cmap = plt.get_cmap("Blues", len(bins) - 1)
    try:
        import cartopy.crs as ccrs, cartopy.feature as cf
        if ax is None:
            ax = plt.figure(figsize=(9, 6)).add_subplot(projection=ccrs.PlateCarree())
        ax.add_feature(cf.STATES.with_scale("10m"), linewidth=0.6)
        ax.add_feature(cf.COASTLINE.with_scale("10m"), linewidth=0.6)
        kw = {"transform": ccrs.PlateCarree()}
    except Exception:                                    # no cartopy / no map data: plain axes
        if ax is None:
            ax = plt.figure(figsize=(9, 6)).add_subplot()
        kw = {}
    m = ax.pcolormesh(grid.lons, grid.lats, field2d, cmap=cmap, norm=BoundaryNorm(bins, cmap.N), **kw)
    plt.colorbar(m, ax=ax, shrink=0.8, label="Snowfall (in)")
    for nm, (la, lo) in {"DCA": (38.85, -77.04), "IAD": (38.95, -77.46), "BWI": (39.18, -76.67)}.items():
        ax.plot(lo, la, "k.", **kw); ax.text(lo + 0.04, la + 0.03, nm, fontsize=8, **kw)
    ax.set_title(title)
    return ax


# ------------------------------------------------------------- field check
def check_model(model, init, fxx=6):
    """Print what one file of a model actually contains, to confirm the VERIFY items."""
    spec = MODELS[model]
    print(f"--- {model} {init:%Y-%m-%d %HZ} f{fxx:03d}")
    if spec.family == "msc":
        for v, lv in [("Precip-Accum", "Sfc"), ("Snow-Accum", "Sfc"), ("IcePellets-Accum", "Sfc"),
                      ("FreezingRain-Accum", "Sfc"), ("Rain-Accum", "Sfc"), ("AirTemp", "AGL-2m"),
                      ("Pressure", "Sfc"), ("AirTemp", "IsbL-0850")]:
            try:
                f = _read(_herbie(spec, init, fxx, variable=v, level=lv), None)[0]
                print(f"  OK  {v:20s} {lv:10s} mean={np.nanmean(f):.3g}")
            except Exception as e:
                print(f"  MISSING {v} {lv}: {type(e).__name__}")
        return
    for prod in [x for x in dict.fromkeys([spec.precip_product, spec.temp_product, spec.sfc_product]) if x]:
        H = _herbie(spec, init, fxx, prod)
        pats = ([":APCP:surface:", ":CSNOW:surface:", ":CICEP:surface:", ":CFRZR:surface:", ":CRAIN:surface:",
                 ":TMP:2 m above ground:", ":PRES:surface:"] + [f":TMP:{p} mb:" for p in P_LEVELS]
                if spec.family == "noaa" else [":tp:", ":ptype:", ":2t:", ":sp:"] + [f":t:{p}:" for p in P_LEVELS])
        for p in pats:
            inv = _inventory(H, p)
            rows = [] if inv is None else list(inv["search_this"])
            print(f"  {prod:10s} {p:14s} {'OK  ' + rows[0] if rows else 'MISSING'}")


# ------------------------------------------------------------- simulated radar
RADAR_MODELS = ("hrrr", "rrfs")
RADAR_GRID = Grid(d=0.03)          # finer than the snow grid, so narrow bands stay sharp
# precip type codes on the radar maps
PT_NONE, PT_SNOW, PT_MIX, PT_RAIN = 0, 1, 2, 3


def radar_type(csnow, cicep, cfrzr, crain):
    """Categorical flags -> one code: any ice pellets or freezing rain, or snow with rain, is mix."""
    code = np.full(csnow.shape, PT_RAIN, dtype=np.uint8)            # unflagged echoes shown as rain
    code = np.where((crain > 0.5) & (csnow <= 0.5), PT_RAIN, code)
    code = np.where((csnow > 0.5) & (crain <= 0.5), PT_SNOW, code)
    code = np.where((cicep > 0.5) | (cfrzr > 0.5) | ((csnow > 0.5) & (crain > 0.5)), PT_MIX, code)
    return code.astype(np.uint8)


def fetch_radar(model, init, grid=RADAR_GRID, hours=None):
    """Hourly composite reflectivity (dBZ) and precip type from one HRRR or RRFS run, on `grid`.
    Returns (valid_times, dbz[T,Y,X] float32 with NaN where missing, ptype[T,Y,X] uint8)."""
    spec = MODELS[model]
    lead = spec.max_lead(init.hour)
    hours = hours or list(range(1, lead + 1))
    Y, X = len(grid.lats), len(grid.lons)
    dbz = np.full((len(hours), Y, X), np.nan, np.float32)
    typ = np.zeros((len(hours), Y, X), np.uint8)
    reg = None
    for k, h in enumerate(hours):
        H = _herbie(spec, init, h, spec.precip_product)
        r, lat, lon = _read(H, r":REFC:entire atmosphere")
        flags = []
        for v in ("CSNOW", "CICEP", "CFRZR", "CRAIN"):
            inv = _inventory(H, f":{v}:surface:")
            rows = [] if inv is None else [x for x in inv["search_this"] if "ave" not in x] or list(inv["search_this"])
            flags.append(_read(H, re.escape(rows[0]))[0] if rows else np.zeros_like(r))
        reg = reg or Regridder(lat, lon, grid)
        dbz[k] = reg(r, "state")
        typ[k] = reg(radar_type(*flags), "nearest")
    return [init + timedelta(hours=h) for h in hours], dbz, typ
