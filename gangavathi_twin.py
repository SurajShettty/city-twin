"""City road twin for Gangavathi and Bangalore - routes, closures, hospital reach and critical roads.

Setup:  pip install osmnx scikit-learn fastapi uvicorn
Run:    python gangavathi_twin.py             (Gangavathi)
        python gangavathi_twin.py bangalore   (central Bangalore)
Open:   http://127.0.0.1:8000  and use the tabs for directions,
        hospital access and weak points. "Close a road" works in all of them.

The page itself is index.html. After editing it, just refresh the browser.

The first run for a city downloads its roads from OpenStreetMap and saves them,
for example to gangavathi_8000m.graphml. Delete that file to download fresh roads.

Each city lists its hospitals (from OpenStreetMap) in hospitals_<city>.json. Set
"use" to true or false to choose which ones count, or add missing ones, then restart.
To add a city, add it to CITIES and create its hospitals file.
"""
import argparse
import heapq
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import osmnx as ox
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

FOLDER = Path(__file__).parent
PAGE_FILE = FOLDER / "index.html"


@dataclass(frozen=True)
class City:
    key: str           # used in file names
    name: str
    center: tuple      # latitude, longitude
    radius_m: int      # metres from the centre to each edge of the map
    zoom: int          # starting zoom level of the map
    reach_minutes: tuple  # limits between the hospital access colours

    @property
    def graph_file(self):
        return FOLDER / f"{self.key}_{self.radius_m}m.graphml"

    @property
    def hospitals_file(self):
        return FOLDER / f"hospitals_{self.key}.json"


CITIES = {city.key: city for city in (
    City("gangavathi", "Gangavathi", (15.4334, 76.5293), 8000, 13, (5, 10, 20)),
    City("bangalore", "Central Bangalore", (12.9756, 77.6050), 3000, 14, (3, 5, 8)),
)}

CRITICAL_COUNT = 10          # how many critical roads to list
CUT_OFF_MINUTES = 60         # delay assumed for roads left with no route, for ranking

# Assumed average speeds in km/h, used where OpenStreetMap has no speed limit.
# These are guesses: adjust them to what you see on the road.
SPEEDS = {
    "trunk": 45, "primary": 35, "secondary": 30, "tertiary": 25,
    "unclassified": 20, "residential": 15, "living_street": 10,
}
DEFAULT_SPEED = 20


def load_graph(city):
    """Load saved roads, or download them on the first run."""
    if city.graph_file.exists():
        return ox.load_graphml(city.graph_file)
    print("Downloading roads from OpenStreetMap...")
    graph = ox.graph_from_point(city.center, dist=city.radius_m, network_type="drive")
    # Keep only roads that can all reach each other, so a route always exists.
    graph = ox.truncate.largest_component(graph, strongly=True)
    ox.save_graphml(graph, city.graph_file)
    return graph


def add_times(graph):
    graph = ox.add_edge_speeds(graph, hwy_speeds=SPEEDS, fallback=DEFAULT_SPEED)
    return ox.add_edge_travel_times(graph)


def add_segment_ids(graph):
    """Give both directions of the same stretch of road one shared ID."""
    ids = {}
    for u, v, data in graph.edges(data=True):
        # The length tells apart different roads joining the same two junctions.
        key = (min(u, v), max(u, v), round(data["length"], 1))
        data["segment"] = ids.setdefault(key, len(ids))
    return graph


def edge_coords(graph, u, v, data):
    """Return one road segment as [longitude, latitude] pairs."""
    if "geometry" in data:
        return [list(point) for point in data["geometry"].coords]
    return [[graph.nodes[n]["x"], graph.nodes[n]["y"]] for n in (u, v)]


def text(value):
    return " / ".join(map(str, value)) if isinstance(value, list) else str(value)


def fastest_open(roads, closed):
    """Return the fastest open road joining two junctions, or None."""
    # Two junctions can be joined by several roads.
    return min((d for d in roads.values() if d["segment"] not in closed),
               key=lambda d: d["travel_time"], default=None)


def open_time(closed):
    """Return a networkx weight function that skips closed segments."""
    def weight(u, v, roads):
        road = fastest_open(roads, closed)
        return road and road["travel_time"]  # None tells networkx to skip it
    return weight


def find_route(graph, a, b, closed=frozenset()):
    """Find the fastest route between two junctions, avoiding closed segments.

    Raises networkx.NetworkXNoPath if the closures leave no way through.
    """
    path = nx.shortest_path(graph, a, b, weight=open_time(closed))
    coords, metres, seconds = [], 0.0, 0.0
    for u, v in zip(path, path[1:]):
        data = fastest_open(graph[u][v], closed)
        coords += edge_coords(graph, u, v, data)
        metres += data["length"]
        seconds += data["travel_time"]
    return {"coords": coords, "km": round(metres / 1000, 2),
            "minutes": round(seconds / 60, 1)}


def load_hospitals(city):
    places = json.loads(city.hospitals_file.read_text(encoding="utf-8"))
    return [place for place in places if place["use"]]


def hospital_reach(graph, sources, closed=frozenset()):
    """Return minutes from the middle of each open segment to a hospital.

    The result maps segment ID to minutes, or to None if it is cut off.
    """
    # Searching backwards from the hospitals gives the time *to* them.
    times = nx.multi_source_dijkstra_path_length(
        graph.reverse(copy=False), sources, weight=open_time(closed))
    reach = {}
    for u, v, data in graph.edges(data=True):
        segment = data["segment"]
        if segment in closed:
            continue
        minutes = (times[v] + data["travel_time"] / 2) / 60 if v in times else None
        best = reach.get(segment)
        # A two-way road can be left at either end: keep the quicker one.
        reach[segment] = minutes if best is None else min(best, minutes or best)
    return reach


def closure_effects(graph, sources):
    """Work out how closing each segment would slow trips to a hospital.

    Returns {closed segment: {affected segment: extra minutes, or None if cut off}}.
    Closing a road only matters to junctions whose quickest trip uses it, so
    only those are recalculated. That is much faster than starting again.
    """
    base = hospital_reach(graph, sources)
    times, paths = nx.multi_source_dijkstra(
        graph.reverse(copy=False), sources, weight=open_time(frozenset()))
    feeders, users = defaultdict(list), {}
    for node, path in paths.items():
        if len(path) > 1:  # path[-2] is the next junction on the way to a hospital
            feeders[path[-2]].append(node)
            users[node] = fastest_open(graph[node][path[-2]], frozenset())["segment"]
    ends = defaultdict(list)  # segment -> (junction it leads to, travel time)
    for _, v, data in graph.edges(data=True):
        ends[data["segment"]].append((v, data["travel_time"]))

    effects = {}
    for root, closed in users.items():
        # Everyone whose trip passes through root is affected.
        affected, stack = {root}, [root]
        while stack:
            new = feeders[stack.pop()]
            affected.update(new)
            stack.extend(new)
        # Find their next best way: first out of the affected area, then within it.
        queue = [(data["travel_time"] + times[y], x)
                 for x in affected for _, y, data in graph.out_edges(x, data=True)
                 if y not in affected and y in times and data["segment"] != closed]
        heapq.heapify(queue)
        retimed = {}
        while queue:
            seconds, x = heapq.heappop(queue)
            if x in retimed:
                continue
            retimed[x] = seconds
            for w, _, data in graph.in_edges(x, data=True):
                if w in affected and w not in retimed and data["segment"] != closed:
                    heapq.heappush(queue, (seconds + data["travel_time"], w))
        effect = effects.setdefault(closed, {})
        for segment in {d["segment"] for *_, d in graph.in_edges(affected, data=True)} - {closed}:
            options = [(retimed.get(v) if v in affected else times[v], t)
                       for v, t in ends[segment]]
            best = min((s + t / 2 for s, t in options if s is not None), default=None)
            extra = None if best is None else best / 60 - base[segment]
            if extra is None or extra > 1e-6:
                effect[segment] = extra
    return effects


def critical_roads(graph, sources):
    """Rank the closures that would hurt hospital access most.

    The score is km of road affected x extra minutes. Neighbouring stretches
    whose closure hits mostly the same roads are listed once, as "similar".
    """
    km = {d["segment"]: d["length"] / 1000 for *_, d in graph.edges(data=True)}
    effects = closure_effects(graph, sources)

    def score(segment):
        return sum(km[s] * (CUT_OFF_MINUTES if extra is None else extra)
                   for s, extra in effects[segment].items())

    def total(segments):
        return sum(km[s] for s in segments)

    ranked = []
    for segment in sorted(effects, key=score, reverse=True):
        effect = effects[segment]
        if not effect:
            break
        # The closed stretch itself is counted, so that neighbours overlap fully.
        hit = effect.keys() | {segment}
        for road in ranked:
            if total(hit & road["hit"]) >= total(hit | road["hit"]) / 2:
                road["similar"].append(segment)
                break
        else:
            if len(ranked) < CRITICAL_COUNT:
                slower = {s: e for s, e in effect.items() if e is not None and e >= 1}
                slower_km = total(slower)
                ranked.append({
                    "id": segment, "similar": [], "hit": hit,
                    "cut_off_km": round(total(s for s, e in effect.items() if e is None), 1),
                    "slower_km": round(slower_km, 1),
                    "extra_minutes": round(sum(km[s] * e for s, e in slower.items())
                                           / slower_km, 1) if slower else 0})
    return [{k: v for k, v in road.items() if k != "hit"} for road in ranked]


def create_app(city, graph, hospitals):
    app = FastAPI(title=f"{city.name} road twin")
    # One feature per segment, so a two-way road is drawn and clicked once.
    segments = {d["segment"]: (u, v, d) for u, v, d in graph.edges(data=True)}
    roads = {"type": "FeatureCollection", "features": [
        {"type": "Feature",
         "properties": {"id": segment,
                        "name": text(d.get("name") or d.get("ref") or "Unnamed road"),
                        "type": text(d.get("highway", "")),
                        "speed": round(d["speed_kph"])},
         "geometry": {"type": "LineString", "coordinates": edge_coords(graph, u, v, d)}}
        for segment, (u, v, d) in segments.items()]}
    sources = set(ox.distance.nearest_nodes(
        graph, [h["lon"] for h in hospitals], [h["lat"] for h in hospitals]))

    def reach_bands(closed):
        """Put each segment in a band, and add up the km of road in each one.

        Bands count up from the quickest; the last one is roads that are cut off.
        """
        bands, km = {}, [0.0] * (len(city.reach_minutes) + 2)
        reach = hospital_reach(graph, sources, closed)
        for segment, minutes in reach.items():
            band = len(km) - 1 if minutes is None else sum(minutes > m for m in city.reach_minutes)
            bands[segment] = band
            km[band] += segments[segment][2]["length"] / 1000
        return reach, bands, [round(k, 1) for k in km]

    normal_km = reach_bands(frozenset())[2]
    critical = critical_roads(graph, sources)

    @app.get("/", response_class=HTMLResponse)
    def home():
        config = json.dumps({"name": city.name, "center": city.center, "zoom": city.zoom,
                             "limits": city.reach_minutes})
        return PAGE_FILE.read_text(encoding="utf-8").replace("__CONFIG__", config)

    @app.get("/roads")
    def get_roads():
        return roads

    @app.get("/route")
    def get_route(lat1: float, lon1: float, lat2: float, lon2: float,
                  closed: list[int] = Query([])):
        a, b = ox.distance.nearest_nodes(graph, [lon1, lon2], [lat1, lat2])
        if a == b:
            raise HTTPException(400, "Both points are at the same junction. Pick points further apart.")
        normal = find_route(graph, a, b)
        if not closed:
            return {**normal, "normal": normal}
        try:
            route = find_route(graph, a, b, set(closed))
        except nx.NetworkXNoPath:
            raise HTTPException(409, "No way through on this map: the closed roads block this trip.")
        return {**route, "normal": normal}

    @app.get("/hospitals")
    def get_hospitals():
        return hospitals

    @app.get("/reach")
    def get_reach(closed: list[int] = Query([])):
        reach, bands, km = reach_bands(set(closed))
        minutes = {s: None if m is None else round(m, 1) for s, m in reach.items()}
        return {"minutes": minutes, "bands": bands, "km": km, "normal_km": normal_km}

    @app.get("/critical")
    def get_critical():
        return critical

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the road twin for a city.")
    parser.add_argument("city", nargs="?", default="gangavathi", choices=CITIES)
    chosen = CITIES[parser.parse_args().city]
    print(f"Loading {chosen.name}...")
    town = add_segment_ids(add_times(load_graph(chosen)))
    print(f"Loaded {len(town.nodes)} junctions and {len(town.edges)} road segments")
    print("Ranking critical roads...")
    uvicorn.run(create_app(chosen, town, load_hospitals(chosen)), host="127.0.0.1", port=8000)
