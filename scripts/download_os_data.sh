#!/usr/bin/env bash
# Downloads the Ordnance Survey open data used as the reference map (OGL licence), SP 100 km square.
set -euo pipefail
mkdir -p data/raw && cd data/raw
curl -L -o vmd_sp.zip "https://api.os.uk/downloads/v1/products/VectorMapDistrict/downloads?area=SP&format=ESRI%C2%AE+Shapefile&redirect"
unzip -o -q vmd_sp.zip -d vmd_sp
curl -L -o openroads_gb_shp.zip "https://api.os.uk/downloads/v1/products/OpenRoads/downloads?area=GB&format=ESRI%C2%AE+Shapefile&redirect"
unzip -o -q openroads_gb_shp.zip "data/SP_RoadLink.*" "data/SP_RoadNode.*" -d openroads_sp
echo "done: now run python scripts/prep_reference.py"
