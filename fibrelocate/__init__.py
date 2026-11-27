"""FibreLocate — georeference fibre network design drawings with no GIS input.

Pipeline: read the sheet -> find the area from street/place names -> lock the
drawing to real road geometry -> detect network kit from the sheet's own legend
-> output a georeferenced network (GeoJSON) with per-element confidence.

Reference "mapping system": Ordnance Survey open data (OS Open Roads + OS
VectorMap District). Contains OS data (c) Crown copyright and database right.
"""

__version__ = "0.1.0"
