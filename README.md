# FibreLocate

FibreLocate takes a fibre network design drawing that carries no GIS data. It works out where the drawing sits on the Ordnance Survey map, finds the network kit and cable routes, and lets a reviewer check and correct the result on a map. The reviewed network then exports to GIS or CAD.

- **Inputs:** vector PDF (including multi-page design packs), scanned JPG/PNG/TIF, CAD DXF (local site grids), and schematics.
- **Coverage:** all of Great Britain, using OS Open Roads, OS Open Names and OS VectorMap District (open data, Open Government Licence).
- **No model APIs:** nothing calls an AI model API, and drawings stay on the server that runs the app.

## The app

```
uvicorn app.main:app --port 8000          # then open http://localhost:8000
```

1. **Upload** drawings, or drop them anywhere on the page. Multi-page PDFs become one job per sheet. A town or postcode hint is optional.
2. **Review** each drawing on the map.
   - The drawing is overlaid on the street map. Use the opacity slider to check alignment.
   - Detected kit (cabinets, chambers, poles, splice closures, distribution points) and cable routes are coloured by type.
   - Every item has a confidence band.
   - The sheet view shows what was detected on the drawing itself.
3. **Correct** anything that's wrong.
   - Drag an item to move it; click it to retype it, rename it, verify it or delete it.
   - Add missing items.
   - Edits save automatically.
4. **If a drawing isn't located, or is flagged uncertain**, either:
   - re-run with a town, village or postcode hint, or
   - use "Fix position by hand": click 2 to 4 matching points on the sheet and the map. The pipeline then snaps the drawing to the roads.
5. **Export** the reviewed network, edits included.
   - Formats: GeoJSON, GeoPackage, Shapefile, KML (Google Earth), CSV, DXF in British National Grid, and a georeferenced image of the drawing (PNG + world file + .prj).
   - "Export all" puts every located drawing in one GeoPackage.

### First start

If `FL_DATA/ref_gb` doesn't exist, the app downloads the OS open data and builds the national reference (about 10 minutes and 1 GB of disk). Progress shows in the header. Building outlines for each 100 km square are fetched the first time a drawing lands there, which takes about 10–20 seconds once per square.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `FL_DATA` | `./data` (`/data` in Docker) | Reference store and jobs. Use a persistent volume when hosted. |
| `APP_PASSWORD` | unset | If set, the whole app asks for this password (HTTP basic auth, any username). Network records are sensitive infrastructure data, so a hosted instance (on Railway, or with `FL_REQUIRE_PASSWORD=1`) stays locked until this is set. Only the health check answers. |
| `FL_ALLOW_OPEN` | unset | Set to `1` to run a hosted instance with no password. Not recommended. |
| `MAX_UPLOAD_MB` | 80 | Per-file upload limit |
| `PORT` | 8000 | Port (Docker / Railway) |

### Run with Docker

```
docker build -t fibrelocate .
docker run -p 8000:8000 -v fibrelocate-data:/data -e APP_PASSWORD=choose-one fibrelocate
```

### Deploy on Railway

1. Push this folder to a GitHub repository and create a Railway service from it. `railway.json` selects the Dockerfile and the `/api/health` health check.
2. Attach a volume at `/data` (3 GB is plenty).
3. Set `APP_PASSWORD`, then generate a domain. Until the password is set, the app answers every request with "locked", so a domain generated early exposes nothing.
4. Use at least 4 GB RAM. The national gazetteer takes about 1 GB, and the first-start build peaks at about 3 GB.

### Privacy notes

Drawings, results and edits stay on the server. The OS data is downloaded from the OS Data Hub. The reviewer's browser requests street-map tiles from OpenStreetMap (or CARTO for the light map), which reveals which areas are being viewed. For sensitive deployments, point the tile layer at a self-hosted tile server or the OS Maps API.

## API

| Method | Path | |
|---|---|---|
| POST | `/api/jobs` | multipart `files` (one or more), optional `hint` ("Rugby" or "CV21 3BH"; separate several with `;`) |
| GET | `/api/jobs`, `/api/jobs/{id}` | list jobs; one job's result plus editable features |
| PUT | `/api/jobs/{id}/features` | save reviewed features (GeoJSON) |
| POST | `/api/jobs/{id}/rerun` | `{"hint": "..."}` |
| POST | `/api/jobs/{id}/manual` | `{"pairs": [{"px": [u, v], "lat": .., "lng": ..}, ...]}` where px is in sheet-preview pixels |
| GET | `/api/jobs/{id}/export/{fmt}` | fmt: geojson, gpkg, shp, kml, csv, dxf, image |
| GET | `/api/export/{fmt}` | all located drawings: gpkg, geojson, csv |
| GET | `/api/health` | readiness and reference-map status |

Command line, without the app:

```
python -m fibrelocate.pipeline drawing.pdf --hint "Rugby" --out out/
```

## How it works

1. **Read the sheet** (`readers.py`, `vision.py`)
   - Text comes from the PDF text layer, or from OCR on scans: rotated street labels are spotted on the map, and the title block is read row by row between its ruled lines.
   - The legend on the sheet teaches the pipeline that operator's symbols, colours and dash styles. Kit is found by template matching, with a scale probe for sheets drawn at a different size.
   - Routes are traced by hue and dash pattern. CAD files use block and layer names instead.
2. **Find the place** (`locate.py`)
   - Street labels are matched against 833,350 named streets across Great Britain. "High Street" alone occurs 2,481 times, so the pipeline resolves names by co-occurrence: the area where all the sheet's streets sit together wins.
   - Towns and postcodes in the title block (1.74 million postcodes) only boost areas the streets agree with. Drawing vocabulary (CLIENT, SCALE, TITLE, Chamber) is excluded, because those words match real place names: Clent, Scales, Titley, Camber.
   - A Hough vote on label positions and angles gives scale, rotation and offset.
3. **Lock to the roads**
   - Robust ICP fits the drawing's kerb lines and buildings to the reference, with a projective fit for scans.
   - Self-check: the street labels must sit on their streets, or the result is reported as uncertain and every item is marked unverified.
4. **Schematics** (`schematic.py`): nodes are placed from their labels ("Jct A / B", "o/s 23 Street") and flagged as inferred.

## Tests

`testset/` holds 20 synthetic drawings over real OS geography in four fictional operator styles. True coordinates are kept in `_groundtruth/`, which the pipeline never sees. `python bench/run_benchmark.py` scores them.

Latest results, with the national reference:

- **Located:** 20 of 20.
- **Accuracy (map-based):** median element error about 0.9 m; about 97% of elements within 3 m.
- **Time:** mean about 18 s per sheet, slowest about 40 s.
- **New regions:**
  - Leicester: 0.8 m median, 50 of 50 items found.
  - Cambridge scan, located from a postcode with no town on the sheet: 0.5 m median, 24 of 25 items found.
- **Trap drawings:** fictional street names, and another town's street names, are both flagged uncertain, with every item marked unverified. Neither is presented as located.
- **Manual fix:** three clicks about 3 m off give about 1 m whole-sheet error after snapping to the roads.

## Honest limits

- The test drawings are synthetic. Their base mapping derives from the same OS data as the reference, so real drawings on OS MasterMap will fit less tightly. Expect 1–3 m.
- The pipeline needs readable street names, or a reviewer's 2–4 clicks. Matching on road shape alone is not built yet.
- Kit detection needs a legend on the sheet, or block names in CAD.
- Greyscale scans: kit is found, but cable routes are not traced.
- Schematics use house-number interpolation. AddressBase would make placement property-level.
- DWG must be saved as DXF first.
- Jobs run one at a time, at about 20–40 s per sheet.

Reference mapping contains OS data © Crown copyright and database right 2026.
