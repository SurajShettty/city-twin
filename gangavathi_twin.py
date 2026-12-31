"""Gangavathi digital twin - Phase 1: road map and fastest route.

Setup:  pip install osmnx scikit-learn fastapi uvicorn
Run:    python gangavathi_twin.py
Open:   http://127.0.0.1:8000  (click a start point, then an end point)

The first run downloads the roads from OpenStreetMap and saves them to
gangavathi.graphml. Delete that file to download fresh roads.
"""
from pathlib import Path

import networkx as nx
import osmnx as ox
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

CENTER = (15.4334, 76.5293)  # latitude, longitude
RADIUS_M = 3500              # metres from the centre to each edge of the map
GRAPH_FILE = Path(__file__).with_name("gangavathi.graphml")

# Assumed average speeds in km/h, used where OpenStreetMap has no speed limit.
# These are guesses: adjust them to what you see on the road.
SPEEDS = {
    "trunk": 45, "primary": 35, "secondary": 30, "tertiary": 25,
    "unclassified": 20, "residential": 15, "living_street": 10,
}
DEFAULT_SPEED = 20


def load_graph():
    """Load saved roads, or download them on the first run."""
    if GRAPH_FILE.exists():
        return ox.load_graphml(GRAPH_FILE)
    print("Downloading roads from OpenStreetMap...")
    graph = ox.graph_from_point(CENTER, dist=RADIUS_M, network_type="drive")
    # Keep only roads that can all reach each other, so a route always exists.
    graph = ox.truncate.largest_component(graph, strongly=True)
    ox.save_graphml(graph, GRAPH_FILE)
    return graph


def add_times(graph):
    graph = ox.add_edge_speeds(graph, hwy_speeds=SPEEDS, fallback=DEFAULT_SPEED)
    return ox.add_edge_travel_times(graph)


def edge_coords(graph, u, v, data):
    """Return one road segment as [longitude, latitude] pairs."""
    if "geometry" in data:
        return [list(point) for point in data["geometry"].coords]
    return [[graph.nodes[n]["x"], graph.nodes[n]["y"]] for n in (u, v)]


def text(value):
    return " / ".join(map(str, value)) if isinstance(value, list) else str(value)


def find_route(graph, start, end):
    """Find the fastest route between two (latitude, longitude) points."""
    a, b = ox.distance.nearest_nodes(graph, [start[1], end[1]], [start[0], end[0]])
    path = nx.shortest_path(graph, a, b, weight="travel_time")
    coords, metres, seconds = [], 0.0, 0.0
    for u, v in zip(path, path[1:]):
        # Two junctions can be joined by several roads: use the fastest.
        data = min(graph[u][v].values(), key=lambda d: d["travel_time"])
        coords += edge_coords(graph, u, v, data)
        metres += data["length"]
        seconds += data["travel_time"]
    return {"coords": coords, "km": round(metres / 1000, 2),
            "minutes": round(seconds / 60, 1)}


def create_app(graph):
    app = FastAPI(title="Gangavathi digital twin")
    roads = {"type": "FeatureCollection", "features": [
        {"type": "Feature",
         "properties": {"name": text(d.get("name", "Unnamed road")),
                        "type": text(d.get("highway", "")),
                        "speed": round(d["speed_kph"])},
         "geometry": {"type": "LineString", "coordinates": edge_coords(graph, u, v, d)}}
        for u, v, d in graph.edges(data=True)]}

    @app.get("/", response_class=HTMLResponse)
    def home():
        return PAGE.replace("__CENTER__", str(list(CENTER)))

    @app.get("/roads")
    def get_roads():
        return roads

    @app.get("/route")
    def get_route(lat1: float, lon1: float, lat2: float, lon2: float):
        route = find_route(graph, (lat1, lon1), (lat2, lon2))
        if not route["coords"]:
            raise HTTPException(400, "Both points are at the same junction. Pick points further apart.")
        return route

    return app


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Gangavathi digital twin</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
 html,body,#map{height:100%;margin:0}
 #panel{position:absolute;z-index:1000;top:12px;right:12px;max-width:220px;
  background:#fff;padding:12px 16px;border-radius:8px;
  font:15px system-ui;box-shadow:0 2px 10px #0003}
</style></head><body>
<div id="map"></div><div id="panel">Click a start point</div>
<script>
const map = L.map('map').setView(__CENTER__, 14);
const panel = document.getElementById('panel');
L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',
  {maxZoom: 19, attribution: '&copy; OpenStreetMap contributors'}).addTo(map);
fetch('/roads').then(r => r.json()).then(data => L.geoJSON(data, {
  interactive: false, style: {color: '#52708f', weight: 2, opacity: .6}
}).addTo(map));
let start = null;
const drawn = L.layerGroup().addTo(map);
map.on('click', async e => {
  const dot = color => L.circleMarker(e.latlng, {radius: 7, color, fillOpacity: 1}).addTo(drawn);
  if (!start) {
    drawn.clearLayers(); start = e.latlng; dot('#15803d');
    panel.textContent = 'Click an end point';
    return;
  }
  const from = start; start = null; dot('#b91c1c');
  const query = new URLSearchParams({lat1: from.lat, lon1: from.lng, lat2: e.latlng.lat, lon2: e.latlng.lng});
  const response = await fetch('/route?' + query);
  const route = await response.json();
  if (!response.ok) { panel.textContent = route.detail; return; }
  L.polyline(route.coords.map(([x, y]) => [y, x]), {color: '#dc2626', weight: 6}).addTo(drawn);
  panel.textContent = `${route.km} km, about ${route.minutes} min. Click to start again.`;
});
</script></body></html>"""


if __name__ == "__main__":
    town = add_times(load_graph())
    print(f"Loaded {len(town.nodes)} junctions and {len(town.edges)} road segments")
    uvicorn.run(create_app(town), host="127.0.0.1", port=8000)
