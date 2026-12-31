# City road twin

What happens to a town when one road closes? This is an interactive map that finds out, using real roads from OpenStreetMap.

It covers **Gangavathi**, a town in Karnataka, India, with the villages around it, and **central Bangalore**.

![Closing SH23 in Gangavathi leaves the villages to the west over 20 minutes from a hospital](docs/closure.png)

*One stretch of SH23 is closed at the railway crossing. The dark red villages are now more than 20 minutes from a hospital.*

## What it found in Gangavathi

With all roads open, 70% of roads (by length) are within 10 minutes of a hospital. The three worst roads to lose are:

| Rank | Road | If one stretch closes |
|---|---|---|
| 1 | SH130, south of town | 60.4 km of road is 18.3 min further from a hospital, on average |
| 2 | SH23, at the railway crossing | 49.4 km of road is 13.1 min further |
| 3 | SH29, north of town | 36.8 km of road is 13.7 min further |

These are estimates. See [Limits](#limits).

## What you can do

### Get directions, and see the detour

Click a start and an end point to get the fastest drive. Drag either pin to change the trip. If a closed road is in the way, you see the new route, the usual one (dotted) and the extra time.

![Directions with a detour around a closed road](docs/directions.png)

### See how far each road is from a hospital

Roads are coloured by drive time to the nearest hospital. Point at a road to see its time.

![Gangavathi roads coloured by drive time to a hospital](docs/hospital-access.png)

### Find the weak points

The app closes every road in turn and ranks the ones that would hurt hospital access most. Pick one to close it and see the effect.

![The most critical roads in Gangavathi, ranked](docs/weak-points.png)

### Close any road

**Close a road** works in every tab. The map and results update straight away, and each closed road is listed with a button to reopen it.

## Run it

You need [Python 3](https://www.python.org/downloads/) (tested with 3.14 on Windows) and an internet connection for the map.

**Windows (PowerShell)**

```powershell
git clone https://github.com/SurajShettty/city-twin.git
cd city-twin
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe gangavathi_twin.py
```

**macOS or Linux**

```bash
git clone https://github.com/SurajShettty/city-twin.git
cd city-twin
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python gangavathi_twin.py
```

Then open http://127.0.0.1:8000. The first run for each city downloads its roads and saves them for next time.

For Bangalore, add the city name to the last command: `gangavathi_twin.py bangalore`.

![Central Bangalore roads coloured by drive time to a hospital](docs/bangalore.png)

## Change it

| To change | Edit |
|---|---|
| Which hospitals count | `hospitals_gangavathi.json` or `hospitals_bangalore.json`: set `"use"` to `true` or `false`, or add a place |
| Assumed driving speeds | `SPEEDS` in `gangavathi_twin.py` |
| Map area and colour limits | `CITIES` in `gangavathi_twin.py` |
| How the page looks | `index.html` |

Restart the app afterwards. For `index.html`, refreshing the browser is enough.

To add a city, add an entry to `CITIES` and create its `hospitals_<city>.json`.

## How it works

- Roads become a network of junctions joined by stretches of road, each with a drive time. [OSMnx](https://osmnx.readthedocs.io/) downloads it and [NetworkX](https://networkx.org/) finds the fastest routes.
- Hospital access comes from one search that starts at every hospital and works backwards along the roads.
- For the weak points, closing a road only affects junctions whose fastest trip used it. The app recalculates just those, which makes it practical to test every road.
- Weak points are ranked by km of road affected × extra minutes. A road left with no route counts as a 60-minute delay.
- [FastAPI](https://fastapi.tiangolo.com/) serves the results, and [Leaflet](https://leafletjs.com/) draws the map.

## Limits

This is a personal project for exploring ideas. **Do not use it for emergencies or real planning decisions.**

- **Drive times are estimates.** Where OpenStreetMap has no speed limit, speeds are assumed. There is no live or rush-hour traffic, so Bangalore times in particular are too short.
- **The map has an edge.** It reaches 8 km from the centre in Gangavathi and 3 km in Bangalore. Roads and hospitals beyond that are ignored, so "no route" can mean the way round is off the map.
- **Hospital lists need local checking.** They come from OpenStreetMap and were chosen by hand. Not every place has been confirmed to take emergencies.
- **It measures roads, not people.** 10 km of empty road counts the same as 10 km of busy streets.

## Data

Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), available under the Open Database License.
