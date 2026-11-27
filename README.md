# FibreLocate

FibreLocate takes a fibre network design drawing that carries no GIS data. It works out where the drawing sits on the map, finds the network kit and cable routes, and lets a reviewer check and correct the result on a map. The reviewed network then exports to GIS or CAD.

- **Inputs:** vector PDF (including multi-page design packs), scanned JPG/PNG/TIF, CAD DXF (local site grids), and schematics.
- **Coverage, switchable in the app (UK / US):**
  - **UK:** all of Great Britain, using OS Open Roads, OS Open Names and OS VectorMap District (open data, Open Government Licence).
  - **US:** any state, using Census TIGER/Line 2024 roads, feature names, places and ZIP codes (public domain).
    - Pick the state in the app. Its map is built the first time a drawing from it arrives: Delaware took 15 s, New Jersey 35 s; large states take a few minutes.
    - New Jersey is built at start-up.
- **US drawing conventions:**
  - engineering scales in feet (`1" = 100'`)
  - CAD in feet
  - USPS street abbreviations and numbered routes ("RT 24", "NJ-24", "CR 513", "US 202", "Route 202")
  - US kit names: handhole, vault, FDH, MST, pedestal, aerial strand, directional bore
  - exports in the State Plane zone the drawing sits in (US feet), found from its location
- **Network and quantities:**
  - spans from kit to kit, with from/to IDs and measured lengths
  - the lengths, fibre counts and duct written on the drawing, attached to the right span and carried along each cable run
  - written vs measured length checks, open ends, and a bill of quantities
- **Construction package:** one ZIP with kit and spans (GeoPackage and CSV), the bill of quantities, a data dictionary and a field-mapping file. A customer's import schema is a new mapping file in `fibrelocate/schemas/`; the code doesn't change. A mapping can:
  - rename layers and fields
  - translate codes (CH to HANDHOLE)
  - add fixed fields (STATUS = PROPOSED)
  - drop unmapped fields
  - split kit into one layer per type (Poles, Handholes, ...)
  - choose feet or metres

  See `schemas/example_split_layers.json`, and export with `?schema=example_split_layers`.
- **No model APIs:** nothing calls an AI model API, and drawings stay on the server that runs the app.

## The app

```
uvicorn app.main:app --port 8000          # then open http://localhost:8000
```

1. **Pick the region** (UK or US) in the header, then **upload** drawings, or drop them anywhere on the page. Multi-page PDFs become one job per sheet. A town, postcode or ZIP code hint is optional.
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
   - Formats: GeoJSON, GeoPackage, Shapefile, KML (Google Earth), CSV, DXF, and a georeferenced image of the drawing (PNG + world file + .prj).
   - Grid coordinates: British National Grid (metres) for UK drawings; NJ State Plane (US survey feet) for US drawings.
   - "Export all" puts every located drawing in one GeoPackage.

### First start

Missing reference stores are downloaded and built on first start. Stores that already exist load first, so one region is usable while the other builds.

- **UK** (`FL_DATA/ref_gb`): about 10 minutes and 1 GB of disk. Building outlines for each 100 km square are fetched the first time a drawing lands there, which takes about 10–20 seconds once per square.
- **New Jersey** (`FL_DATA/ref_us_nj`): about 1 minute and 75 MB, from census.gov.

Progress shows in the header.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `FL_DATA` | `./data` (`/data` in Docker) | Reference store and jobs. Use a persistent volume when hosted. |
| `APP_PASSWORD` | unset | If set, the app opens on a sign-in page asking for this password. A signed session cookie then keeps the user in for 30 days; changing the password signs everyone out. Scripts can send HTTP basic auth with any username. Network records are sensitive infrastructure data, so a hosted instance (on Railway, or with `FL_REQUIRE_PASSWORD=1`) stays locked until this is set. Until then only the health check answers. |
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
   - Street labels are matched against 833,350 named streets across Great Britain, or 130,604 in New Jersey. "High Street" alone occurs 2,481 times in GB, and "Main Street" 157 times in New Jersey. The pipeline therefore resolves names by co-occurrence: the area where all the sheet's streets sit together wins.
   - US names are normalised the same way on both sides. "N Main St" becomes NORTH MAIN STREET. Every numbered-route spelling becomes one name: "State Rte 24", "RT 24" and "NJ-24" all become ROUTE 24. Each road also carries its TIGER alternate names, so a label written either way matches.
   - Towns and postcodes in the title block (1.74 million postcodes) only boost areas the streets agree with. Drawing vocabulary (CLIENT, SCALE, TITLE, Chamber) is excluded, because those words match real place names: Clent, Scales, Titley, Camber.
   - A Hough vote on label positions and angles gives scale, rotation and offset.
3. **Lock to the roads**
   - Robust ICP fits the drawing's kerb lines and buildings to the reference, with a projective fit for scans.
   - Self-check: the street labels must sit on their streets, or the result is reported as uncertain and every item is marked unverified.
4. **Network and quantities** (`network.py`)
   - Routes are split at the kit they pass through. Underground runs pass through handholes and aerial runs through poles; ambiguous kit counts only when the line runs right through it.
   - Pieces broken by labels or dashes are rejoined, and open ends heading for a nearby box are completed.
   - Quantity text ("262' 144F 2-1.25\" HDPE", "86m 48F 1x50mm duct") is attached to the nearest span running the same way. Fibre counts and duct are carried along a run through boxes where exactly two same-kind spans meet.
5. **Schematics** (`schematic.py`): nodes are placed from their labels ("Jct A / B", "o/s 23 Street") and flagged as inferred.

## Tests

`testset/` holds 20 synthetic drawings over real OS geography in four fictional operator styles. True coordinates are kept in `_groundtruth/`, which the pipeline never sees. `python bench/run_benchmark.py` scores them.

`testset_us/` holds 8 New Jersey drawings in three fictional US operator styles, generated with `python gen/generate.py --us`:

- feet scales and US legends
- aerial strand on poles, handholes and vaults
- a scan, a ZIP-code-only sheet, a rotated sheet, a high-level design and a CAD file in feet
- the clutter of real prints: parcel lines, house numbers, a general-notes box over the map, and a match line

Score them with `FL_REF=data/ref_us_nj FL_TESTSET=testset_us python bench/run_benchmark.py`. Latest US results:

- **Located:** 8 of 8.
- **Whole-sheet error:** median about 0.65 m. Range 0.3–1.6 m, except a 1" = 200' high-level design with only five street labels, at 5.8 m.
- **Kit:** 154 of 157 items found, with no false detections.
- **Item accuracy:** median position error 0.9 m; 82% of items within 3 m. Most of the rest are on the high-level design.
- **Time:** about 20 s per sheet, slowest about 35 s.
- **Quantities** (US set, vector PDF and CAD sheets):
  - written lengths read and attached to the right span: 64 of 64
  - fibre counts: 68 of 69
  - duct sizes: 28 of 28
  - spans completed kit to kit: 82%; the rest are flagged as open ends for review
- **Quantities on scans:** read in strips along each traced cable, uprighted and cleaned of the parallel lines.
  - Clean scans: about 9 of 18 written lengths, and 16 of 19 fibre counts.
  - Cluttered scans (house numbers and lot lines beside the cable): 3 of 15 written lengths, 8 of 11 fibre counts.
- **Other states:** Delaware drawings (Dover, Newark) were located to 0.6–0.7 m, with exports in Delaware State Plane.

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

- The test drawings are synthetic. Their base mapping derives from the same OS or TIGER data as the reference, so real drawings will fit less tightly: on OS MasterMap, or on US county parcel and planimetric base maps. Expect 1–3 m. TIGER centrelines are themselves only good to a few metres in places.
- The US reference has roads but no building outlines.
- Quantities on scanned drawings: read along each cable, but small text over lot lines and house numbers is still often missed, so scans rely more on measured lengths.
- US schematics are placed at junctions only; TIGER address ranges are not used yet.
- The pipeline needs readable street names, or a reviewer's 2–4 clicks. Matching on road shape alone is not built yet.
- Kit detection needs a legend on the sheet, or block names in CAD.
- Greyscale scans: kit is found, but cable routes are not traced.
- Schematics use house-number interpolation. AddressBase would make placement property-level.
- DWG must be saved as DXF first.
- Jobs run one at a time, at about 20–40 s per sheet.

Reference mapping contains OS data © Crown copyright and database right 2026. US reference mapping: US Census Bureau TIGER/Line 2024 (public domain).
