"""End-to-end live test: fetch and prepare a short window from every model's newest run, exactly as a
real storm would, and report timing and sanity numbers. Uses a pretend storm starting 18 h after now."""
import sys, time, traceback
from datetime import datetime, timedelta, timezone
import numpy as np
sys.path.insert(0, "pipeline")
import dmv_fetch as F

LATENCY_H = {"ecmwf_ifs": 7, "ecmwf_aifs": 7, "gfs": 5, "cmc_gdps": 5, "rgem": 4, "rrfs": 3, "hrrr": 2}
now = datetime.now(timezone.utc).replace(tzinfo=None, minute=0, second=0, microsecond=0)
onset = now + timedelta(hours=18)
ends = F.step_end_times(onset, before_h=6, after_h=12)          # 6 three-hour steps
grid = F.Grid()
out = {}
models = sys.argv[1:] or list(F.MODELS)
for m in models:
    t0 = time.time()
    try:
        init = F.candidate_inits(m, now, LATENCY_H[m], 1)[0]
        ds = F.fetch_run(m, init, ends, grid, LATENCY_H[m])
        q = F._qpf(ds); tm = ds["tmax_k"].values
        assert not np.isnan(tm).all(), "no column temperatures were read"
        out[m] = (f"OK   {init:%d %HZ} run  {time.time()-t0:5.0f}s  max 3h precip {np.nanmax(q):.2f} in  "
                  f"Tmax {np.nanmin(tm):.0f}-{np.nanmax(tm):.0f} K  steps with data {int((~np.isnan(q).all(axis=(1,2))).sum())}/{len(ends)}")
        if "snow" in ds:
            out[m] += f"  snow/sleet/fzra/rain totals {', '.join(f'{np.nansum(ds[k].values):.0f}' for k in ('snow','sleet','fzra','rain'))}"
    except Exception as e:
        traceback.print_exc()
        out[m] = f"FAIL {time.time()-t0:5.0f}s {type(e).__name__}: {str(e)[:200]}"
    print(f"{m:11s} {out[m]}", flush=True)
print(f"\n==== SMOKE FETCH (pretend onset {onset:%Y-%m-%d %HZ}) ====")
for m, s in out.items():
    print(f"{m:11s} {s}")
