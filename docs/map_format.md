# Litter Map Format (v1)

**Owner:** Efe (Path Finding & Optimization)
**Status:** Internal format, v1. The real drone map format from Volatus / Dr. Ferguson is still unknown; when it arrives, a small adapter will convert it into this format. Nothing downstream of `world.py` should need to change.
**Code:** `src/walle_planner/world.py` (`load_world`, `world_from_dict`)
**Example:** `maps/example.yaml`

---

## 1. Purpose

The litter map tells the planner, for one mission:

1. where the robot starts and returns to (`home`),
2. where the known obstacles are (`obstacles`),
3. where the litter is (`items`).

It is the planner's input interface. Every value is checked when the map is loaded, so a bad file stops the mission before the robot moves.

---

## 2. Coordinate frame and units

| Property | Value |
|---|---|
| Frame name | `local_en` (local East-North) |
| Origin | Lower-left (south-west) corner of the planning area |
| +x | East |
| +y | North |
| Units | Metres (`_m`) and kilograms (`_kg`); the unit is part of every key name |
| Planning area | `grid.width_m` × `grid.height_m` from `config/default.yaml` (currently 50 m × 50 m) |

The `frame` field is required and must be exactly `local_en`. This guards against feeding raw GPS latitude/longitude (degrees) into a planner that works in metres.

**Converting GPS to `local_en`** (for the future adapter). Over a 50 m area a flat-earth approximation is accurate to well under a centimetre:

```
x_m = R · cos(lat₀) · (lon − lon₀)
y_m = R · (lat − lat₀)
```

with R = 6 371 000 m, angles in radians, and (lat₀, lon₀) the GPS position of the map's lower-left corner.

---

## 3. File structure

YAML. Top level must contain **exactly** these four keys:

| Key | Type | Description |
|---|---|---|
| `frame` | string | Must be `local_en` |
| `home` | mapping | Start / return position |
| `obstacles` | list | Known obstacles. Use `[]` if there are none |
| `items` | list | Litter to collect. Use `[]` if there are none |

A blank key (`items:` with nothing after it) is **rejected**: YAML reads it as `null`, and a blank list is more likely a mistake than an intention.

### 3.1 `home`

| Key | Type | Rule |
|---|---|---|
| `x_m` | number | Finite. Zero and negative allowed |
| `y_m` | number | Finite. Zero and negative allowed |

### 3.2 `obstacles[]`

Each entry has a `type` that decides its other keys.

**Circle** (trees, rocks, poles, people):

| Key | Type | Rule |
|---|---|---|
| `id` | string | Non-empty; unique among obstacles |
| `type` | string | `circle` |
| `x_m`, `y_m` | number | Centre. Finite |
| `radius_m` | number | Finite, > 0 |

**Polygon** (benches, buildings, fences, flower beds):

| Key | Type | Rule |
|---|---|---|
| `id` | string | Non-empty; unique among obstacles |
| `type` | string | `polygon` |
| `points_m` | list of `[x, y]` | At least 3 points, in order around the edge (clockwise or counter-clockwise). The last point connects back to the first; do not repeat the first point at the end. Enclosed area must be ≥ 1e-9 m² |

### 3.3 `items[]`

| Key | Type | Rule |
|---|---|---|
| `id` | string | Non-empty; unique among items (an item and an obstacle may share an id) |
| `x_m`, `y_m` | number | Centre. Finite |
| `weight_kg` | number | Finite, > 0 |
| `radius_m` | number | Finite, > 0. Used to keep the robot's front edge clear of the item when stopping to pick it up |

### 3.4 Rules that apply everywhere

- **Exact keys:** every mapping must have exactly the keys listed. Missing and unknown keys (including typos such as `weight` for `weight_kg`) are errors.
- **Numbers:** must be real numbers. Text (`"5"`), booleans (`true`), `null`, NaN and infinity are rejected.
- **IDs:** must be strings. Write `id: "7"`, not `id: 7`.

---

## 4. Example

```yaml
frame: local_en

home:
  x_m: 2.0
  y_m: 2.0

obstacles:
  - id: tree-1
    type: circle
    x_m: 10.0
    y_m: 10.0
    radius_m: 0.8
  - id: bench-1
    type: polygon
    points_m: [[20.0, 20.0], [22.0, 20.0], [22.0, 21.0], [20.0, 21.0]]

items:
  - id: can-1
    x_m: 5.0
    y_m: 8.0
    weight_kg: 0.015
    radius_m: 0.04
  - id: bottle-1
    x_m: 30.0
    y_m: 25.0
    weight_kg: 0.025
    radius_m: 0.04
```

---

## 5. Two kinds of problems

| Kind | Examples | What happens | Where |
|---|---|---|---|
| **Invalid file** | Missing key, text where a number belongs, negative radius, duplicate id, zero-area polygon, wrong `frame` | `MapError`; the map is rejected and the mission does not start | `world.py` |
| **Valid file, uncollectable item** | Item heavier than `items.payload_limit_kg`, outside the planning area, inside an obstacle, unreachable, no valid stopping position for the arm | The item is **skipped and listed with a reason** in the plan report; the mission continues with the rest | `planner.py` (not yet written) |

`world.py` checks the map's **form**. It does not read the config, so it doesn't know the payload limit or map size; those checks belong to the planner.

---

## 6. Error messages

Every `MapError` names the exact location of the problem, so it can be found in a large file:

| Problem | Message |
|---|---|
| Negative weight on the second item | `items[1].weight_kg must be > 0, got -1.0` |
| Typo in a key | `items[0] is missing key(s): weight_kg` |
| Unknown obstacle type | `obstacles[0].type must be 'circle' or 'polygon', got 'square'` |
| Bad polygon point | `obstacles[1].points_m[2] must be a pair [x, y], got 5` |
| Points in a straight line | `obstacles[1].points_m encloses zero area` |
| Same id twice | `duplicate item id 'can-1' at items[2]` |
| Blank list | `items must be a list (use [] for none), got None` |
| GPS frame by mistake | `frame must be 'local_en', got 'wgs84'` |

Indices count from 0: `items[1]` is the second item in the file.

---

## 7. Known limitations (v1)

| Limitation | Why it's acceptable for now | Revisit when |
|---|---|---|
| Self-intersecting ("bow-tie") polygons are not detected | Unlikely from a drone map; area check still catches degenerate shapes | The real map format is known |
| No terrain types (grass, sand, gravel) | The drone map is not known to include them; the planner treats all free ground as equal cost | Terrain data becomes available |
| No item class (trash vs recycling) | Classification happens on the robot's camera at pickup | Never, unless the drone map starts providing it |
| Item shape is a circle (`radius_m`) | Enough to keep the robot's front edge clear | The arm needs orientation information |
| Static map only | Unexpected obstacles are detected by the ultrasonic sensors during the mission, not stored in this file | n/a |

---

## 8. Open questions

| Question | Owner | Affects |
|---|---|---|
| What format will the real drone map use, and how accurate are its positions? | Dr. Ferguson / Volatus | The adapter; how much margin to add around items and obstacles |
| Will the drone map provide item size, or only weight? | Dr. Ferguson / Volatus | Whether `radius_m` needs a default |
| Where is the map's origin (the lower-left corner) in GPS terms? | Xue (localization) | The GPS → `local_en` conversion |
