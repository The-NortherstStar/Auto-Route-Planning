"""lidarplan: the "Paper C" survey planner (curved contour lines, fixed-rate altitude
profiles, Dubins turns, exact split into scans).

Origin: written by TamirHB4 (github.com/TamirHB4/lidarplan). The planner modules were
imported here, with the owner's agreement, as a package of the desktop app. The original
project's web server, web page, reports and mission-file exports are not included.

Changes made here: terrain comes only from a DTM file, in any CRS rasterio reads (no
download); planning can be cancelled and reports progress; density counts only slopes that
face the scanner, and is measured on the lines as flown.
"""
