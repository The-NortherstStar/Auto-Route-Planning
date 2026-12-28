"""lidarplan: the "Paper C" survey planner (curved contour lines, fixed-rate altitude
profiles, Dubins turns, exact split into scans).

Origin: written by TamirHB4 (github.com/TamirHB4/lidarplan). The planner modules were
imported here, with the owner's agreement, as a package of the desktop app. The original
project's web server, web page, reports and mission-file exports are not included.

Changes made here:
- terrain comes from a DTM file, in any CRS rasterio reads. The original's GEDTM30 download is kept
  in gedtm, which saves such a file;
- planning can be cancelled and reports progress;
- density counts only slopes that face the scanner, allows for scan lines fanning out in bends,
  and is measured on the lines as flown;
- the first line starts closer to the polygon's edge where a strip would stay without points;
- the altitude profile changes its vertical speed as little as possible within a band around the
  desired height, inside the first MTA zone (calm); Paper C's profile (profile) is still there;
- added: line editing (edit), figures per scan and line (metrics), terrain split (regions) and
  lines along side valleys (corridors). The last two are off by default.
"""
