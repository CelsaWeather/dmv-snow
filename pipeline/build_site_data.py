"""Combine the daily model runs into site/data/latest.json for the dashboard.
Per model and per 3-hour step: snowfall (snow water x the model's own Kuchera ratio; AIFS counts precip as snow
where the column is at or below freezing) and liquid precipitation. Mean and median are taken per step over the
models that have output for that step."""
import base64, gzip, json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, xarray as xr
sys.path.insert(0, "pipeline")
import dmv_fetch as F

src, out = Path(sys.argv[1]), Path(sys.argv[2])
issue = sys.argv[3]
G = F.Grid()


def snow_steps(ds):
    tm = ds["tmax_k"].values
    R = F.kuchera(np.nan_to_num(tm, nan=F.T0))
    if "snow" in ds:
        q = sum(ds[k].values for k in ("snow", "sleet", "fzra", "rain"))
        s = ds["snow"].values * R
    else:
        q = ds["qpf_total"].values
        s = np.where(np.nan_to_num(tm, nan=999) <= F.T0, q, 0.0) * R
    s = np.where(np.isnan(q), np.nan, s)
    return s, q


def pack(a, scale):
    v = np.where(np.isfinite(a), np.round(a * scale), 65535).clip(0, 65535).astype("<u2")
    return base64.b64encode(gzip.compress(v.tobytes(), 9)).decode()


models, snow, qpf = {}, {}, {}
for p in sorted(src.glob("*.nc")):
    ds = xr.load_dataset(p)
    m = ds.attrs["model"]
    s, q = snow_steps(ds)
    snow[m], qpf[m] = s, q
    models[m] = dict(init=ds.attrs["init"], max_lead_h=int(ds.attrs["max_lead_h"]),
                     steps_with_data=int((~np.isnan(q).all(axis=(1, 2))).sum()))
    times = [str(t)[:13] for t in ds["time"].values]
if not models:
    sys.exit("no model runs found")
with np.errstate(all="ignore"):
    S = np.stack(list(snow.values())); Q = np.stack(list(qpf.values()))
    blends = {"mean": (np.nanmean(S, 0), np.nanmean(Q, 0)), "median": (np.nanmedian(S, 0), np.nanmedian(Q, 0))}
fields = {m: {"snow": pack(snow[m], 1000), "qpf": pack(qpf[m], 1000)} for m in models}
fields.update({k: {"snow": pack(v[0], 1000), "qpf": pack(v[1], 1000)} for k, v in blends.items()})
data = dict(issued=issue, built=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), times=times,
            grid=dict(lat_min=G.lat_min, lat_max=G.lat_max, lon_min=G.lon_min, lon_max=G.lon_max, d=G.d,
                      ny=len(G.lats), nx=len(G.lons)),
            scale=1000, models=models, fields=fields)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(data, separators=(",", ":")))

# optional: append this outlook's day-by-day totals at key sites to a small CSV archive (kept in the repository)
if len(sys.argv) > 4:
    import csv, os
    arch = Path(sys.argv[4]); arch.parent.mkdir(parents=True, exist_ok=True)
    sites = {"IAD": (38.95, -77.46), "DCA": (38.85, -77.04), "BWI": (39.18, -76.67)}
    srcs = {**{m: (snow[m], qpf[m]) for m in models}, "model_average": blends["mean"], "model_median": blends["median"]}
    rows = []
    for name, (la, lo) in sites.items():
        i, j = int(round((la - G.lat_min) / G.d)), int(round((lo - G.lon_min) / G.d))
        for src_name, (s_arr, q_arr) in srcs.items():
            for day in range(len(times) // 8):
                sl = slice(day * 8, day * 8 + 8)
                rows.append(dict(issued=issue, site=name, source=src_name, day=day + 1,
                                 run=models.get(src_name, {}).get("init", "")[:13],
                                 snow_in=round(float(np.nansum(s_arr[sl, i, j])), 2),
                                 precip_in=round(float(np.nansum(q_arr[sl, i, j])), 3)))
    new_file = not arch.exists()
    with open(arch, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new_file:
            w.writeheader()
        w.writerows(rows)
    print(f"appended {len(rows)} rows to {arch}")
print(f"wrote {out} ({out.stat().st_size // 1024} KB): {', '.join(models)}")
