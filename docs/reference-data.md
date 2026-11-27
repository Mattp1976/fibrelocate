# Reference data for fine placement: what exists beyond Madison

Tested 27 November 2026. Registry and fetch code: `fibrelocate/sources.py`. Re-run the tests with
`python bench/sources_check.py` (40 of 40 passed on the test date).

## The short answer

- Madison is not unique, but it is at the good end. Of the eight places we were asked about, **two match Madison**
  (sharp imagery and a true kerb layer): Denver / Jefferson County and Charlotte / Mecklenburg County.
  Philadelphia also does. Seattle has sharp imagery but with a restrictive licence and only a partial kerb layer.
- **Sharp imagery (about 30 cm or better) is common**: we fetched it successfully from 20 states plus DC.
- **Kerb lines are rare**: we found and fetched 11 layers, all city or county level, in 8 states plus DC. No state
  publishes kerbs statewide. Most places have none.
- **Two of the eight places have neither**: Fort Bend County / Houston and Alaska (Talkeetna) fall back to the
  national imagery at about 0.6 m, which will not give 0.1 to 0.5 m.
- Most sources **do not publish a positional accuracy**. Where one is published it is around 0.3 m, which sets a
  floor: matching a drawing perfectly to imagery that is itself 0.3 m out still leaves it 0.3 m out.
- Licences vary and several are silent. Two are restrictive (King County imagery, New York City kerbs). See below.

## How to read the tables

- **Tested** means a small sample (a 60 to 80 m square of imagery, or a 300 m square of kerb lines) was actually
  fetched from this machine for a real location, and for imagery that we looked at the picture.
- **Published accuracy** is quoted only when the publisher states it. **Not stated** means we found no figure in
  the service's own metadata; it does not mean the data is poor, and a figure may exist in documents we did not read.
- **Expected placement** is our own estimate from pixel size and whether kerbs exist. Only Madison has been
  measured. Treat every other figure in that column as untested.
- Pixel sizes are as published by the service. "Licence: not stated" means the service metadata carries no licence
  text; ask the publisher before commercial use.

## The eight places asked about

| Place | Imagery (tested) | Kerb data (tested) | Expected placement (estimate) | Licence notes |
|---|---|---|---|---|
| Madison, WI (baseline) | Wisconsin WROC mosaic, 7.6 cm to 30 cm by county, 2018-2025. Accuracy not stated. https://dnrmaps.wi.gov/arcgis_image/rest/services/DW_Imagery/EN_Image_Basemap_Latest_Leaf_Off/ImageServer | City curb line. Accuracy not stated. https://maps.cityofmadison.com/arcgis/rest/services/Public/OPEN_DATA_ENGR/MapServer/9 | 0.1 to 0.5 m (measured earlier in this project) | Neither service states a licence |
| Denver, CO (city) | Only a 2018 city tile cache at 0.30 m. Accuracy not stated. https://tiles.arcgis.com/tiles/zdB7qR0BtYrg0Xpl/arcgis/rest/services/Aerial2018_tilecache/MapServer | Edge of pavement lines, with a kerb / no-kerb attribute. Accuracy not stated. https://services1.arcgis.com/zdB7qR0BtYrg0Xpl/arcgis/rest/services/ODC_TRANS_EDGEOFPAVEMENT_L/FeatureServer/204 | 0.2 to 0.5 m from the kerbs; the imagery is old and coarse | Kerb layer terms end "NOT FOR ENGINEERING PURPOSES" and require the user to indemnify the City (https://www.arcgis.com/home/item.html?id=868598d521bc45d5962a873ee4e603c4). Imagery: no licence on the item |
| Jefferson County, CO (west Denver suburbs) | DRAPP 2022, 15 cm. Accuracy not stated. https://gisportal.jeffco.us/image/rest/services/DRAPP/DRAPP2022/ImageServer | Edge of pavement 2024 lines. https://gisportal.jeffco.us/server2/rest/services/Planimetric/Edge_Of_Pavement_Line_Static/MapServer/15 | 0.1 to 0.5 m | Imagery: "Creative Commons Attribution 3.0" plus DRCOG terms at https://drcog.org/legal-terms (not read by us). Kerbs: not stated |
| Charlotte / Mecklenburg County, NC | NC OneMap, 15 cm, statewide, four-year cycle. **Published: "RMSE of 1.0 ft X and Y"** (0.30 m). https://services.nconemap.gov/secure/rest/services/Imagery/Orthoimagery_Latest/ImageServer | County edge-of-pavement polygons. Accuracy not stated. https://meckgis.mecklenburgcountync.gov/server/rest/services/EdgeOfPavementImpervious/MapServer/0 | 0.2 to 0.5 m | Imagery under NC OneMap terms, https://www.nconemap.gov/pages/terms (not read by us). Kerbs: not stated |
| Fort Bend County / Houston, TX | **None found at 30 cm or better.** State service is NAIP 2022 at 60 cm (https://imagery.geographic.texas.gov/server/rest/services/NAIP/NAIP22_NCCIR_60cm/ImageServer); the state's 15 cm service covers central Texas only | **None for the county.** City of Sugar Land publishes street pavement polygons (https://interactivemaps.sugarlandtx.gov/512/rest/services/Street_Pavement/MapServer/0) | 1 to 3 m (no better than street centrelines) outside Sugar Land | Not stated. The county's own GIS server (gisweb.fortbendcountytx.gov) returned HTTP 522 and could not be checked |
| Seattle / King County, WA | King County 2025, 7.6 cm urban, 15 cm rural. Accuracy not stated. https://gismaps.kingcounty.gov/arcgis/rest/services/BaseMaps/KingCo_Aerial_2025/MapServer | Partial: Seattle Public Utilities "curb and gutter" drainage lines. Present at one of our two test points, absent at the other. https://services.arcgis.com/ZOyb2t4B0UYuYNYH/arcgis/rest/services/SPU_DWW_Surface_Drainage_Curb_and_Gutter/FeatureServer/1 | 0.2 to 0.5 m where kerb lines exist | **Restricted.** Imagery is EagleView's: "governed by the license agreement between King County and EagleView Technologies"; "Any sale of this map or information on this map is prohibited except by written permission of King County"; "not intended for use as a survey product" |
| New Jersey | Statewide 2020, 1 ft (30.5 cm), WMS. Accuracy not stated. https://img.nj.gov/imagerywms/Natural2020 | None found | 0.3 to 1 m | WMS capabilities give "AccessConstraints: none" |
| Pennsylvania | Statewide PEMA 2021-2023 (https://imagery.pasda.psu.edu/arcgis/rest/services/pasda/PEMAImagery2021_2023/MapServer); Philadelphia 2025 (https://imagery.pasda.psu.edu/arcgis/rest/services/pasda/PhiladelphiaImagery2025/MapServer). Pixel size and accuracy not stated by the services; samples show lane markings clearly | Philadelphia only: city curb lines. https://services.arcgis.com/fLeGjb7u4uXqeF9q/arcgis/rest/services/curblines/FeatureServer/0 | Philadelphia 0.2 to 0.5 m; rest of state 0.3 to 1 m | Imagery: not stated. Kerbs: provided "as is", user holds the City harmless |
| Minnesota (Twin Cities, Anoka County) | MnGeo WMS: 7-county metro 2025 at 30 cm (covers Anoka); Hennepin 2022, Ramsey 2020 and Dakota 2026 at 15 cm. Accuracy not stated. https://imageserver.gisdata.mn.gov/cgi-bin/wms | None found. (A "Minneapolis Curb" layer exists but is parking rules, not kerb geometry) | 0.3 to 1 m in Anoka; 0.2 to 0.6 m in Hennepin / Ramsey / Dakota | Not stated in the WMS capabilities |
| Alaska (Talkeetna) | **None found at 30 cm or better.** National fallback only | Alaska DOT curbs exist for state routes (https://services.arcgis.com/r4A0V7UzH9fcLVvv/arcgis/rest/services/Curbs_AKDOT/FeatureServer/0): present in Anchorage, **nothing at Talkeetna** | 1 to 3 m | Kerb layer explicitly allows "commercial use" with attribution (https://www.arcgis.com/home/item.html?id=0cda11a91f444eb9a2f04e9f45148313) |

National fallback everywhere in the US: USGS NAIP Plus,
https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer. The service describes itself as
"6 inches to 1 meter". At our Denver, Seattle, Fort Bend and Talkeetna test points it was visibly coarser than
30 cm. US Government work.

## Other states with sharp imagery (all tested)

| State | Service | Pixel | Year | Accuracy | Licence |
|---|---|---|---|---|---|
| DC | https://imagery.dcgis.dc.gov/dcgis/rest/services/Ortho/Ortho_2025/ImageServer | 8 cm | 2025 | not stated | "Creative Commons Attribution 4.0" |
| Virginia (Fairfax County only) | https://www.fairfaxcounty.gov/gisimagery/rest/services/AerialPhotography/2026AerialPhotography3inch/ImageServer | 7.6 cm | 2026 | not stated | not stated |
| Maryland | https://mdgeodata.md.gov/imagery/rest/services/SixInch/SixInchImagery/ImageServer | 15 cm | 2023-2025 | not stated | not stated |
| New York | https://orthos.its.ny.gov/arcgis/rest/services/wms/Latest/MapServer | about 30 cm as served (source 15 or 30 cm) | 2022-2025 | not stated | "as is" disclaimer, no restriction stated |
| Connecticut | https://cteco.uconn.edu/ctraster/rest/services/images/Ortho_2023_tiled/ImageServer | 7.6 cm | 2023 | not stated | not stated |
| Massachusetts | https://tiles.arcgis.com/tiles/hGdibHYSPO59RG1h/arcgis/rest/services/Massachusetts_Aerial_Imagery_2025/MapServer | 15 cm | 2025 | not stated | "No restrictions apply to these data" |
| Vermont | https://maps.vcgi.vermont.gov/arcgis/rest/services/EGC_services/IMG_VCGI_CLR_WM_CACHE/ImageServer | 15 cm | 2021-2025 | not stated | service says "NONE" |
| Indiana | https://di-ingov.img.arcgis.com/arcgis/rest/services/DynamicWebMercator/Indiana_Current_Imagery/ImageServer | 15 cm, some 7.6 cm | 2022-2025 | not stated | "Creative Commons 0 (CC0)" |
| Kentucky | https://kyraster.ky.gov/arcgis/rest/services/ImageServices/Ky_KYAPED_Phase3_3IN/ImageServer | 7.6 cm | not stated | not stated | not stated |
| Tennessee | https://tnmap.tn.gov/arcgis/rest/services/BASEMAPS/IMAGERY_WEB_MERCATOR/MapServer | 15 cm (2022 on), 30 cm before | rolling | not stated | not stated |
| Arkansas | https://gis.arkansas.gov/arcgis/rest/services/ImageServices/IMAGERY_9IN_2023/ImageServer | 23 cm | 2023 | not stated | not stated |
| Iowa | https://ortho.gis.iastate.edu/arcgis/rest/services/ortho/ortho_2023_2025_nc/ImageServer | not stated | 2023-2025 | not stated | not stated |
| Oregon | https://imagery.oregonexplorer.info/arcgis/rest/services/OSIP_2024/OSIP_2024_WM/ImageServer | 30.5 cm | 2024 | not stated | service says "None." |
| Texas (15 central counties incl. Austin) | https://imagery.geographic.texas.gov/server/rest/services/StratMap/StratMap21_NCCIR_CapArea_Brazos_Kerr/ImageServer | 15 cm | 2021 | not stated | not stated |

## Other kerb layers (all tested)

| Place | Layer | Accuracy | Licence |
|---|---|---|---|
| New York City | Curb 2022: https://services6.arcgis.com/yG5s3afENB5iO9fj/arcgis/rest/services/Curb_2022/FeatureServer/4 | **Published:** "developed to meet American Society for Photogrammetry and Remote Sensing (ASPRS) Class 1 (one) horizontal mapping standards", from 0.5 ft imagery at 1 inch = 100 ft mapping | **Restricted wording:** "Limited to use defined by the New York City Office of Technology & Innovation" |
| Washington, DC | Curb: https://maps2.dcgis.dc.gov/dcgis/rest/services/DCGIS_DATA/Transportation_WebMercator/MapServer/115 | not stated | not stated on the layer |
| Centennial, CO | Edge of pavement 2024 polygons, "the flowline (i.e. lowest point in curb)": https://maps.centennialco.gov/arcgis/rest/services/Planimetrics_2024/MapServer/1 | not stated | not stated |

In our overlays the kerb lines sat on the visible kerbs in the imagery for Madison, Denver, Jefferson County,
Philadelphia, DC and New York City. That is a visual check at one point each, not a measurement.

## What we could not reach or could not use

Not listed in the registry. "Unreachable" means this machine's network could not connect; the service may be fine.

- Unreachable: Ohio (geo.oit.ohio.gov), Virginia statewide (gismaps.vdem.virginia.gov), Delaware
  (imagery.firstmap.delaware.gov), Indiana University (maps.indiana.edu), South Carolina (www.gis.sc.gov), Rhode
  Island (maps.rigis.org), Fort Bend County (gisweb / gis.fortbendcountytx.gov, HTTP 522), Douglas County CO
  pavement edge (apps.douglas.co.us, HTTP 502), denvergov.org.
- Reached but unusable: Louisiana DOTD 2024 metro imagery returned blank pictures at our New Orleans and Baton
  Rouge points (https://maps.dotd.la.gov/imagery/rest/services/Imagery); Sugar Land "Orthos_2022" has no layers;
  Jefferson County imagery is blank over the City of Denver; Matanuska-Susitna Borough's GIS folder and one Texas
  imagery folder ask for a login ("Token Required").
- Houston-Galveston Area Council's public server lists only an imagery index, no imagery
  (https://gis.h-gac.com/arcgis/rest/services/Imagery).
- Not searched: the 29 states not named above. Absence from this document means "not checked", except where a
  row says "none found".

## Great Britain

**Free (Ordnance Survey open data).** None of it has kerb or road-edge geometry at survey accuracy.

- OS OpenMap Local is 1:10,000 mapping that OS itself calls "one of the most detailed generalised open mapping
  products available" (https://docs.os.uk/os-downloads/products/maps-and-imagery-portfolio/os-openmap-local).
  Generalised means shapes are simplified and moved for legibility. Published accuracy: not stated on that page.
- OS Open Zoomstack is a basemap built "by combining elements of OS OpenData", scale "1:5 000 000 to 1:10 000"
  (https://docs.os.uk/os-downloads/products/maps-and-imagery-portfolio/os-open-zoomstack). No sharper than
  OpenMap Local.
- OS Open Roads is a road centreline network, the British counterpart of TIGER. It downloads without a key
  (https://api.os.uk/downloads/v1/products/OpenRoads; the product list was tested). Published accuracy: not
  checked by us.

**Free (Environment Agency / Defra, England).**

- Lidar composite, 1 m grid, as a WMS: tested, a hillshade sample came back for central London.
  https://environment.data.gov.uk/spatialdata/lidar-composite-digital-terrain-model-dtm-1m/wms . The service
  states "Fees: NONE" and "made freely available by Defra and its agencies for your use". A 1 m grid is too coarse
  to fix a kerb to 0.5 m.
- Vertical aerial photography: "resolutions between 10cm and 50cm", flown "on a project by project basis", so
  patchy, not national. The catalogue page shows "No Licence Provided"
  (https://ckan.publishing.service.gov.uk/dataset/vertical-aerial-photography). We did not find a working image
  service for it and did not test it.
- We did not check Scottish or Welsh equivalents.

**Licensed (OS MasterMap Topography Layer / OS NGD).** This is the British equivalent of a city kerb layer, and
it is national.

- Published accuracy, as quoted from OS by HM Land Registry: 1:1250 urban survey, absolute RMSE "<±0.5m" (95%
  confidence "<±0.8m"); 1:2500 rural resurvey "<±1.1m"; older 1:2500 rural "<±2.8m"; 1:10,000 mountain and
  moorland "<±4.1m" (https://www.gov.uk/government/publications/land-registry-plans-the-basis-of-land-registry-applications/land-registry-plans-the-basis-of-land-registry-plans-practice-guide-40-supplement-1).
- Access: download through the OS Data Hub as "GML 2.1.2, GeoPackage, vector tiles", or the OS NGD API
  (https://docs.os.uk/os-downloads/topography/os-mastermap-topography-layer). The API refused our request without
  a key (HTTP 401 from https://api.os.uk/features/ngd/ofa/v1/collections/trn-fts-roadtrackorpath-3/items), as expected.
- Cost: the Premium plan includes "free premium data (API transactions) up to £1,000 per month"; it is "free
  for PSGA (Public Sector Geospatial Agreement) Members" (https://www.ordnancesurvey.co.uk/developers/os-data-hub).
  We did not sign up and **did not read the licence terms**. Whether positions derived from MasterMap may be
  delivered to a customer who is not themselves licensed must be confirmed with OS before this route is offered.

**What this means in plain terms.**

- Free-only in Britain: about 1 to 4 m from road centrelines, the same as today. We found nothing free that would
  reliably bring that under 1 m nationally. (Our estimate; not tested on a British drawing.)
- Licensed: MasterMap's published urban accuracy of 0.5 m RMSE reaches the top of the 0.1 to 0.5 m target in
  towns, and not in rural areas (1.1 m or worse). It cannot support a 0.1 m claim anywhere.
- For 0.1 m in Britain the realistic routes are the customer's own survey data, coordinates already in the CAD
  file (below), or commercial aerial imagery, which we did not evaluate.

## Do the drawings already carry their own coordinates?

Sometimes, and when they do it removes the need for any of the above. We checked the ten sample PDFs in
`/tmp/realdl` for geospatial metadata (PDF `Measure` / viewport dictionaries) and for printed coordinates.

| File | Made by | Geospatial metadata in the PDF | Coordinates printed on the sheets |
|---|---|---|---|
| anoka.pdf | Acrobat PDFMaker (assembled) | **Yes, on 2 of 35 pages** (pages 6-7, the index sheets): a geospatial viewport with latitude/longitude for its four corners | none found |
| denver_hyper.pdf | AutoCAD Map 3D 2019 | Scale only (13 of 13 pages) | Latitude/longitude callouts for cabinets, marked "APPROX." |
| denver_verizon.pdf | PDF-XChange (from CAD) | Scale only (14 of 14) | Latitude/longitude for handholes, 6 decimal places |
| fortbend1.pdf | Acrobat | Scale only (15 of 17) | none (stationing only) |
| madison.pdf | AutoCAD Map 3D 2022 | Scale only (11 of 11) | A note naming the coordinate system ("HARN/WI.DaneWI-F"), no coordinates |
| mcnc.pdf | Acrobat | Scale only (240 of 240) | none in the first 40 pages (stationing only) |
| pa_gigapower.pdf | Scanned, OCR | None | Latitude/longitude beside poles, 7 decimal places |
| portage.pdf | AutoCAD Map 3D 2023 | Scale only (18 of 18) | none |
| seattle_sample.pdf | Civil 3D 2024 | None (empty viewport list) | Datum note only ("NAD 83 (2011)") |
| talkeetna.pdf | AutoCAD Map 3D 2021 | Scale only (14 of 14) | none |

What that tells us:

- **Geospatial PDF metadata is the exception: 1 file in 10, and there only on the index sheets.** Its embedded
  projection is labelled Missouri State Plane although the corners are in Minnesota, so the corner coordinates
  look usable but the metadata needs a sanity check before it is trusted. We did not measure how accurate the
  Anoka corners are.
- Seven of ten carry a "scale only" measure dictionary. That gives the drawing scale for free (useful) and no
  position.
- **None of the ten has State Plane grid ticks or northing/easting labels.**
- Three print latitude/longitude for individual structures. A few of those per sheet would place the sheet
  directly, but one set is marked approximate and their accuracy is unknown (6 decimal places is about 0.1 m of
  precision, which says nothing about how they were obtained).
- CAD files: five of the ten PDFs were plotted directly from AutoCAD Map 3D or Civil 3D, and the Madison sheets name a
  county coordinate system, so the original DWG was very likely drawn in real-world coordinates. In general a
  DWG or DXF from those tools is often, but not reliably, in a State Plane or county system; the system is
  frequently not recorded in the file, and some drawings use local or shifted coordinates. We had no CAD files to
  test, so this is stated from general practice, not from evidence here. **Asking the customer for the DWG, and
  for the coordinate system it was drawn in, is the cheapest route to survey-grade placement.**

## Risks to state to a customer

1. **Coverage is a patchwork.** Kerb data exists for a minority of cities. Two of eight test places have no sharp
   imagery at all.
2. **Licences.** King County imagery and New York City kerbs carry restrictive wording. Denver's kerb layer says
   "NOT FOR ENGINEERING PURPOSES". Roughly half the services state no licence at all, which is not the same as
   permission. Nobody here has taken legal advice or accepted any terms.
3. **Accuracy is mostly unpublished.** Only North Carolina imagery (0.30 m RMSE) and New York City kerbs publish a
   figure. Sub-0.3 m claims rest on our own measurement in one city.
4. **Services move.** These are live government servers with no service guarantee: two Texas hosts and one Denver
   host we expected were already gone or unreachable. `bench/sources_check.py` should be run before relying on them.
5. **Age.** Imagery ranges from 2018 (Denver) to 2026; streets rebuilt since the flight will not match.
