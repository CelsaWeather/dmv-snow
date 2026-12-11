"""Fetch one model's newest synoptic run (00/06/12/18Z) of simulated radar. Usage: radar_fetch.py MODEL OUTDIR"""
import sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
sys.path.insert(0, "pipeline")
import dmv_fetch as F

LATENCY_H = {"hrrr": 2, "rrfs": 3}
model, out = sys.argv[1], Path(sys.argv[2])
now = datetime.now(timezone.utc).replace(tzinfo=None)
init = F.candidate_inits(model, now, LATENCY_H[model], 1)[0]
t0 = time.time()
times, dbz, typ = F.fetch_radar(model, init)
out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out / f"radar_{model}.npz", dbz=dbz, typ=typ, init=init.isoformat(),
                    times=np.array([t.isoformat() for t in times]))
print(f"{model} {init:%Y-%m-%d %HZ}: {len(times)} frames in {time.time()-t0:.0f}s; "
      f"max {np.nanmax(dbz):.0f} dBZ; echoes >=20 dBZ in {np.mean(np.nanmax(dbz, axis=(1,2)) >= 20):.0%} of frames; "
      f"type counts where >=15 dBZ: {np.bincount(typ[dbz >= 15], minlength=4).tolist()}")
