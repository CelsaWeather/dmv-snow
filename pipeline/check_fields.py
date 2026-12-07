"""Live check: does every model's newest run contain the fields the pipeline reads?
Prints one block per model, then a summary. Exits 0 even when fields are missing, so the log is always complete."""
import sys, traceback
from datetime import datetime, timezone
import numpy as np
sys.path.insert(0, "pipeline")
import dmv_fetch as F

LATENCY_H = {"ecmwf_ifs": 7, "ecmwf_aifs": 7, "gfs": 5, "cmc_gdps": 5, "rgem": 4, "rrfs": 3, "hrrr": 2}
now = datetime.now(timezone.utc).replace(tzinfo=None)
summary = {}
for m, spec in F.MODELS.items():
    try:
        init = F.candidate_inits(m, now, LATENCY_H[m], 1)[0]
        F.check_model(m, init, fxx=6)
        # decode one precipitation field for real, to prove the GRIB reader works end to end
        if spec.family == "noaa":
            H = F._herbie(spec, init, 6, spec.precip_product)
            msgs = F._acc_messages(H)
            f, lat, lon = F._read(H, F.re.escape(msgs[0][2]))
        elif spec.family == "ecmwf":
            f, lat, lon = F._read(F._herbie(spec, init, 6, spec.precip_product), r":tp:")
        else:
            f, lat, lon = F._read(F._herbie(spec, init, 6, variable="Precip-Accum", level="Sfc"), None)
        reg = F.Regridder(lat, lon, F.Grid())
        summary[m] = f"OK   run {init:%Y-%m-%d %HZ}, precip field {f.shape}, regrid to DMV grid ok"
    except Exception as e:
        traceback.print_exc()
        summary[m] = f"FAIL {type(e).__name__}: {str(e)[:150]}"
print("\n==== SUMMARY ====")
for m, s in summary.items():
    print(f"{m:11s} {s}")
