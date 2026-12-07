# dmv-snow
Experimental composite snowfall forecasts for the DC–Maryland–Virginia region: model blends, verification, and a season-long blend contest.

## What's here

- **Daily outlook** (`.github/workflows/daily.yml`): every day after the 12Z runs, GitHub Actions fetches the newest
  run of ECMWF IFS, ECMWF AIFS, GFS, CMC GDPS, RGEM, RRFS and HRRR, regrids them to a 0.05° DMV grid in 3-hour steps,
  and publishes 72-hour snowfall and precipitation maps (each model, plus mean and median) to the project website.
  It can also be started by hand from the Actions tab ("Daily outlook" → "Run workflow").
- **Pipeline** (`pipeline/`): `dmv_fetch.py` downloads and prepares model output; `check_fields.py` and
  `smoke_fetch.py` are live tests.
- **Website** (`site/`): a static page that reads `data/latest.json`.

Experimental model guidance, not an official forecast. Data: NOAA/NCEP, ECMWF (CC BY 4.0),
Environment and Climate Change Canada.
