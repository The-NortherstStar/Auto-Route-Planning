# User Guide — LiDAR Drone Route Planner

A step-by-step walkthrough for planning a survey, reviewing the plan, and
exporting it. Only *Pick area on map* needs internet.

---

## 1. Launch

- **Packaged build:** double-click `LidarRoutePlannerCivilian.exe` in the bundle folder.
- **From source:** `python desktop.py`

The window has a **map** with its tools on the left, and a panel on the right with two tabs:
**Setup** (terrain, polygon, settings) and **Result** (the plan). The bar on top switches between
the map, the 3-D view and a side-by-side comparison, lists the plans made so far, and holds the
**Plan** button. Under the map, **Flight order** shows the flights one after another.

---

## 2. Load terrain

**Open DTM…** (*Setup*, or the File menu) and pick a GeoTIFF DTM. **Clear** removes it, with the
polygon and any results.

**Pick area on map…** needs no DTM and no coordinates. It opens a street map (OpenStreetMap):

- Drag to move, wheel to zoom. *Go to* jumps to a place if you do have its coordinates.
- Click the corners of the survey polygon. Double-click or Enter finishes, Backspace takes the last
  one back, *Clear* starts over. Drag a corner to move it. The size is shown; at most 6 km².
- **Get terrain** downloads the open 30 m model GEDTM30 around it and opens it with your polygon, ready
  to plan. Without a polygon it gets a square around the middle of the map.

A polygon loaded or drawn before is shown dashed, and used unless you draw a new one. The map shows
only in this window; the main map shows the terrain. The places you look at are sent to
`tile.openstreetmap.org` and the area to `s3.opengeohub.org`. Terrain downloaded before opens from this
computer.

The model smooths narrow gullies and cliffs, and **around the Dead Sea its heights are about 100 m too
high** (the app warns). Use a better DTM where you have one.

- **Move** by dragging, in every tool, also while drawing. **Zoom** with the wheel. The picture
  sharpens where you stop, on a DTM of any size.
- **All** shows the whole DTM, **Area** zooms to the polygon.
- The corner of the map shows the coordinates and ground height under the cursor.

---

## 3. Set the survey polygon

- **Draw:** the **Polygon** tool. Click the corners; double-click or Enter finishes, Backspace takes
  the last one back, Esc cancels.
- **Change:** the same tool, once there is a polygon. Drag a corner to move it, click or drag an
  edge to add one, right-click a corner to remove it. Ctrl+Z undoes. **New** draws another polygon;
  the current one stays until the new one is finished.
- **Type or load:** *Enter coordinates…* in *Setup*, or *Load polygons* in the File menu.

A finished plan stays on the map when the polygon or a setting changes. **Result** then says it is
out of date, with a button to plan again and one to go back to the polygon and settings it was made
from.

---

## 4. Plan

Choose the settings in *Setup*, then click **Plan**. It takes from under a minute to several minutes, depending on the
area. You can move around the map meanwhile; **Cancel** keeps what was there before.

- Lines follow the terrain's contours and may curve, each at one steady speed.
- **Lift.** A steady climb does not disturb the IMU; changing the vertical speed does. So a line
  does not follow the ground: anywhere within 30 % of the desired height is equally good, and the
  altitude changes its vertical speed as seldom and as gently as possible (at most 0.3 m/s²).
  Height is made up in the turns. The *Lift* settings hold the desired height, the allowed
  difference and the acceleration limit. Turning *Calm altitude* off gives Paper C's own lift:
  level pieces and full-rate ramps close to the ground.
- **MTA zones.** A pulse that returns after the next one is sent has an ambiguous range. The lift
  keeps the scan fan inside the first zone (250 m at 600 kHz, less a 5 % margin) as far as the
  terrain allows. On slopes that fall away, the outermost beams may pass it at any height;
  **Result** shows the share of such pulses, and they do not count towards the density. A lower
  pulse rate or a smaller scan angle reduces them.
- The polygon is split into **scans**; one scan is one flight. Each has its own colour, with its
  number where it starts. Turns are thin dashed lines. Where a line is cut between two scans, the
  second one repeats the last part of it.

**Settings.** Every planner setting is in *Setup*, in sections. The button beside a setting
shows its default and puts it back; a changed setting is bold. Point at a setting to read what it
does. Settings are remembered. Two are off by default:

- *Split into terrain regions* gives parts of the polygon that slope in different directions their
  own family of lines. That usually means more lines and turns: plan with and without it and
  compare the times.
- *Fly along side valleys* adds a line along the floor of a deep valley that the other lines cross,
  and lets those lines stay high over it.

---

## 5. Review the plan

**Result** answers three questions first: *Is it safe?*, *Is the data good?*, *How long?* Under them
is what to check; **show ›** takes the map there. *Safe* means height above the DTM's bare ground:
trees, buildings and power lines are not in it, so check those yourself.

- **Lines.** Click a line on the map, choose it in the list, or step through them in flight order
  with **Previous line** and **Next line** (Ctrl+Left, Ctrl+Right). The panel shows its density, side
  overlap, height above ground, speed and time; the ground is coloured by that line alone; a chart
  under the map shows its altitude, vertical speed and overlap. ⚠ marks a line with something to check.
- **Ground cells.** The box on the map chooses the colours: only the ground below the target, the
  density everywhere, or none. Point at a cell to see its density, how much each line gives it, from
  how far and at what slant, and why it is thin. Dotted rays lead to the lines that see it. Click to
  keep the cell in the panel, double-click to zoom to it. Zoomed in, every cell shows its density.
  A cell is a square of ground (5 m; *Density cell* under *Fine tuning*), not a volume.
- **Flight order.** Click a flight to select it, **Play** to watch the drone fly the plan, on the map
  or in 3-D. Transits between home and the scans are not played.
- **Plan versions.** Every plan of a polygon is kept until another DTM or polygon file is opened (the
  last eight). Choose one in the top bar to go back to it. **Compare** puts two side by side: the
  maps move together, and a table shows what differs.

**Changing lines.** With the **Lines** tool, drag a line to bend it, or drag its end to shorten
or lengthen it. **Add** adds a line, **Delete** removes the selected one. A selected line's
speed and height are set in **Result**. After every change the altitudes, turns, density and scans
are worked out again. Ctrl+Z and Ctrl+Y undo and redo.

**Files.**

- *Flight files* (needs a **home point**: the **Home** tool): one QGroundControl `.plan` and one
  JSON per scan, and a KML for Google Earth. **Open every `.plan` in QGroundControl and check it
  before flying**: altitudes are in the DTM's height system, and the files have not been tested on
  an autopilot.
- *HELIOS++ surveys*: a terrain mesh and one survey per scan, for simulation.
- *GeoJSON* and *CSV*: lines and turns with altitudes, in the DTM's coordinate system.

---

## 6. The constant-altitude planner

The earlier planner is under **Tools ▸ Constant-altitude planner**: straight passes, each at one
altitude. Loading routes from a file (File menu) switches to it. *Setup* then shows its settings:
altitude above ground, overlap, minimum points per m², speed and pulse rate. **Compute Route** draws
the passes coloured by altitude, and dots where the estimate stays below the target. Its GeoJSON has
one point per waypoint; its CSV has `index, x, y, z, target_agl_m, pass_id`.

---

## Troubleshooting

| Symptom | Likely cause / fix |
|---------|--------------------|
| **Plan** is greyed out | No polygon yet: draw one or enter coordinates. |
| "Open a DTM first" | Load a DTM before a polygon or a route. |
| Thin cells in valleys | Often ground hidden from the lines: point at a cell to see which line misses it and why. |
| **Compare** is greyed out | It needs two plans of the same polygon. |
