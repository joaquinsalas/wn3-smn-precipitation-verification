# Data directory

Only the official SMN station catalogue (`EstacionesClimatologicas.kmz`) is
tracked. The download scripts create the following structure (ignored by git):

```
data/
├── EstacionesClimatologicas.kmz      SMN station catalogue (keys, coordinates, links)
├── smn/<state>/diaNNNNN.txt          SMN daily climatological files
├── wn3_ensemble/                     WN3 64-member cases
│   ├── cases/cases_YYYYMMDDT1200Z.csv.gz
│   ├── requests_summary.json         initializations required by the SMN sample
│   └── download_failures.json
├── wn3_percentiles/                  WN3 Earth Engine percentile-sum cases (same layout)
├── gfs/                              GFS GRIB2 messages (grib/), cases (cases/), inventories
├── wn3_cell_field/                   gridded WN3 field for the cell-by-cell figure
└── municipalities/                   municipal boundary shapefile (user supplied)
```
