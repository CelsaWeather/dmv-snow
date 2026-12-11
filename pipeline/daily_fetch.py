"""Fetch and prepare one model's newest run for the daily outlook. Usage: daily_fetch.py MODEL ISSUE_ISO OUTDIR
ISSUE_ISO is the issue time (UTC, on a 3-hour mark): only runs finished by then are used."""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
sys.path.insert(0, "pipeline")
import dmv_fetch as F

LATENCY_H = {"ecmwf_ifs": 7, "ecmwf_aifs": 7, "gfs": 5, "cmc_gdps": 5, "rgem": 4, "rrfs": 3, "hrrr": 2}
HOURS = 72
model, issue, out = sys.argv[1], datetime.fromisoformat(sys.argv[2]), Path(sys.argv[3])
ends = [issue + timedelta(hours=3 * (i + 1)) for i in range(HOURS // 3)]
# runs finished by the moment this job starts count (not just by the issue time), so the
# 3:10 pm run picks up the 18Z HRRR and RRFS
cutoff = datetime.now(timezone.utc).replace(tzinfo=None)
init = F.candidate_inits(model, cutoff, LATENCY_H[model], 1)[0]
ds = F.fetch_run(model, init, ends, F.Grid(), LATENCY_H[model])
out.mkdir(parents=True, exist_ok=True)
ds.to_netcdf(out / f"{model}.nc")
print(f"{model}: {init:%Y-%m-%d %HZ} run saved, {len(ends)} steps")
