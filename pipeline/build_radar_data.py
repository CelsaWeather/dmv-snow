"""Pack the radar runs into web/data/radar.json. Usage: build_radar_data.py INDIR OUTFILE"""
import base64, gzip, json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
sys.path.insert(0, "pipeline")
import dmv_fetch as F

src, out = Path(sys.argv[1]), Path(sys.argv[2])
G = F.RADAR_GRID
def pack(a):
    return base64.b64encode(gzip.compress(np.ascontiguousarray(a).tobytes(), 9)).decode()
models = {}
for p in sorted(src.glob("radar_*.npz")):
    z = np.load(p, allow_pickle=False)
    dbz = np.where(np.isfinite(z["dbz"]), np.clip(np.round(z["dbz"]), 0, 80), 255).astype(np.uint8)
    models[p.stem.split("_", 1)[1]] = dict(init=str(z["init"]), times=[str(t)[:13] for t in z["times"]],
                                           dbz=pack(dbz), typ=pack(z["typ"].astype(np.uint8)))
if not models:
    sys.exit("no radar runs found")
data = dict(built=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
            grid=dict(lat_min=G.lat_min, lat_max=G.lat_max, lon_min=G.lon_min, lon_max=G.lon_max, d=G.d,
                      ny=len(G.lats), nx=len(G.lons)), models=models)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(data, separators=(",", ":")))
print(f"wrote {out} ({out.stat().st_size // 1024} KB): {', '.join(f'{m} {v['init'][:13]} ({len(v['times'])} frames)' for m, v in models.items())}")
