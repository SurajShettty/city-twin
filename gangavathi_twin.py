"""Gangavathi digital twin - routes, closures, hospital reach and critical roads.

Setup:  pip install osmnx scikit-learn fastapi uvicorn
Run:    python gangavathi_twin.py
Open:   http://127.0.0.1:8000  (click a start point, then an end point)
        Use "Close roads" to block roads and see how the route changes.
        Use "Hospital reach" to colour roads by drive time to a hospital.
        Use "Critical roads" to see which closures would hurt hospital access most.

The first run downloads the roads from OpenStreetMap and saves them to
gangavathi_8000m.graphml. Delete that file to download fresh roads.

Hospitals are listed in hospitals.json (from OpenStreetMap). Set "use" to true
or false to choose which ones count, or add missing ones, then restart.
"""
import heapq
import json
from collections import defaultdict
from pathlib import Path

import networkx as nx
import osmnx as ox
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

CENTER = (15.4334, 76.5293)  # latitude, longitude
RADIUS_M = 8000              # metres from the centre to each edge of the map
GRAPH_FILE = Path(__file__).with_name(f"gangavathi_{RADIUS_M}m.graphml")
HOSPITALS_FILE = Path(__file__).with_name("hospitals.json")
REACH_MINUTES = (5, 10, 20)  # limits between the hospital reach colours
CRITICAL_COUNT = 10          # how many critical roads to list
CUT_OFF_MINUTES = 60         # delay assumed for roads left with no route, for ranking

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


def load_hospitals():
    places = json.loads(HOSPITALS_FILE.read_text(encoding="utf-8"))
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


def create_app(graph, hospitals):
    app = FastAPI(title="Gangavathi digital twin")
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
        bands, km = {}, [0.0] * (len(REACH_MINUTES) + 2)
        for segment, minutes in hospital_reach(graph, sources, closed).items():
            band = len(km) - 1 if minutes is None else sum(minutes > m for m in REACH_MINUTES)
            bands[segment] = band
            km[band] += segments[segment][2]["length"] / 1000
        return bands, [round(k, 1) for k in km]

    normal_km = reach_bands(frozenset())[1]
    critical = critical_roads(graph, sources)

    @app.get("/", response_class=HTMLResponse)
    def home():
        return (PAGE.replace("__CENTER__", str(list(CENTER)))
                .replace("__REACH_MINUTES__", str(list(REACH_MINUTES))))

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
        bands, km = reach_bands(set(closed))
        return {"bands": bands, "km": km, "normal_km": normal_km}

    @app.get("/critical")
    def get_critical():
        return critical

    return app


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Gangavathi digital twin</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
 html,body,#map{height:100%;margin:0}
 #panel{position:absolute;z-index:1000;top:12px;right:12px;width:280px;
  background:#fff;padding:12px 16px;border-radius:8px;
  font:15px system-ui;box-shadow:0 2px 10px #0003;
  box-sizing:border-box;max-height:calc(100% - 50px);overflow:auto}
 #panel button{font:inherit;margin:10px 6px 0 0;padding:4px 10px;cursor:pointer}
 #panel button[aria-pressed=true]{background:#1f2937;color:#fff}
 #reach-key{margin-top:10px;font-size:14px;line-height:1.6}
 #reach-key i{display:inline-block;width:20px;height:5px;margin-right:8px;vertical-align:middle}
 #critical-list{margin-top:10px;font-size:14px}
 #critical-list button{display:block;width:100%;margin:4px 0 0;text-align:left;font-size:13px}
 .rank{background:#db2777;border:2px solid #fff;border-radius:50%;color:#fff;
  font:bold 12px/18px system-ui;text-align:center}
 .hospital{background:#fff;border:2px solid #be123c;border-radius:4px;color:#be123c;
  font:bold 13px/16px system-ui;text-align:center}
 #closures{margin-top:8px;color:#555}
</style></head><body>
<div id="map"></div><div id="panel">
 <div id="message" role="status">Click a start point</div>
 <button id="mode" aria-pressed="false">Close roads</button><button id="reopen" hidden>Reopen all</button>
 <button id="reach" aria-pressed="false">Hospital reach</button>
 <button id="critical" aria-pressed="false">Critical roads</button>
 <div id="closures"></div>
 <div id="reach-key" hidden></div>
 <div id="critical-list" hidden></div>
</div>
<script>
const map = L.map('map').setView(__CENTER__, 13);
const $ = id => document.getElementById(id);
const say = message => { $('message').textContent = message; };
L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',
  {maxZoom: 19, attribution: '&copy; OpenStreetMap contributors'}).addTo(map);

const OPEN = {color: '#52708f', weight: 2, opacity: .8, dashArray: null};
const CLOSED = {color: '#111', weight: 5, opacity: 1, dashArray: '4 7'};
const LIMITS = __REACH_MINUTES__;
const COLORS = ['#15803d', '#eab308', '#ea580c', '#991b1b'];
const BANDS = COLORS.map((color, i) => ({
  color, weight: i ? 3 : 2,
  label: i === 0 ? `Under ${LIMITS[0]} min`
    : i < LIMITS.length ? `${LIMITS[i - 1]} to ${LIMITS[i]} min` : `Over ${LIMITS[i - 1]} min`,
}));
BANDS.push({label: 'No route on this map', color: '#7e22ce', weight: 5});
const closed = new Map();  // segment id -> road on the map
const drawn = L.layerGroup().addTo(map);
let closing = false, start = null, trip = null, request = 0;
const layers = new Map();  // segment id -> road on the map
const critical = new Map();  // segment id -> line weight, while critical roads are shown
let reach = null, reachRequest = 0;  // reach is null while hospital reach is off

function roadStyle(road) {
  const {id} = road.properties;
  if (closed.has(id)) return CLOSED;
  if (critical.has(id)) return {...OPEN, color: '#db2777', weight: critical.get(id), opacity: 1};
  const band = reach && BANDS[reach[id]];
  return band ? {...OPEN, color: band.color, weight: band.weight} : OPEN;
}
const roads = L.geoJSON(null, {renderer: L.canvas(), interactive: false, style: roadStyle,
  onEachFeature: (road, layer) => layers.set(road.properties.id, layer)}).addTo(map);
const loaded = fetch('/roads').then(r => r.json()).then(data => { roads.addData(data); });

function clickRoad(latlng) {
  // Pick the nearest road, as long as the click is within 12 pixels of it.
  const point = map.latLngToLayerPoint(latlng);
  let nearest = null, best = 12;
  roads.eachLayer(layer => {
    const hit = layer.closestLayerPoint(point);
    if (hit && hit.distance < best) { nearest = layer; best = hit.distance; }
  });
  if (!nearest) { say('No road there. Click closer to a road.'); return; }
  toggleRoad(nearest);
}

function toggleRoad(layer) {
  const {id, name} = layer.feature.properties;
  if (closed.delete(id)) { layer.setStyle(roadStyle(layer.feature)); say(`Reopened: ${name}`); }
  else { closed.set(id, layer); layer.setStyle(CLOSED).bringToFront(); say(`Closed: ${name}`); }
  closuresChanged();
}

function closuresChanged() {
  $('closures').textContent = closed.size ? `Closed road segments: ${closed.size}` : '';
  $('reopen').hidden = !closed.size;
  document.querySelectorAll('#critical-list button').forEach(button =>
    button.setAttribute('aria-pressed', closed.has(+button.dataset.id)));
  if (trip) showRoute();
  if (reach) showReach();
}

$('mode').onclick = () => {
  closing = !closing;
  $('mode').setAttribute('aria-pressed', closing);
  $('mode').textContent = closing ? 'Done' : 'Close roads';
  if (closing) say('Click a road to close or reopen it');
  else if (trip) showRoute();
  else say(start ? 'Click an end point' : 'Click a start point');
};
$('reopen').onclick = () => {
  closed.clear();
  roads.setStyle(roadStyle);
  say(start ? 'Click an end point' : 'Click a start point');
  closuresChanged();
};

const dot = (point, color) =>
  L.circleMarker(point, {radius: 7, color, fillOpacity: 1, interactive: false}).addTo(drawn);
const line = (coords, style) =>
  L.polyline(coords.map(([x, y]) => [y, x]), {interactive: false, ...style}).addTo(drawn);

const addClosed = query => closed.forEach((_, id) => query.append('closed', id));

const hospitals = L.layerGroup();
fetch('/hospitals').then(r => r.json()).then(list => list.forEach(({name, lat, lon}) =>
  L.marker([lat, lon], {title: name, alt: name, bubblingMouseEvents: true,
    icon: L.divIcon({className: 'hospital', html: 'H', iconSize: [16, 16]})}).addTo(hospitals)));

async function showReach() {
  const current = ++reachRequest, query = new URLSearchParams();
  addClosed(query);
  const result = await (await fetch('/reach?' + query)).json();
  if (current !== reachRequest) return;  // closures changed, or reach was turned off
  reach = result.bands;
  roads.setStyle(roadStyle);
  $('reach-key').hidden = false;
  $('reach-key').innerHTML = '<b>Drive to nearest hospital</b>' + BANDS.map(({label, color}, i) => {
    const change = result.km[i] - result.normal_km[i];
    const note = Math.abs(change) < .05 ? '' : ` (${change > 0 ? '+' : ''}${change.toFixed(1)})`;
    return `<div><i style="background:${color}"></i>${label}: ${result.km[i]} km${note}</div>`;
  }).join('');
}

function setReach(on) {
  $('reach').setAttribute('aria-pressed', on);
  if (on) { hospitals.addTo(map); reach ??= {}; showReach(); return; }
  reachRequest++; reach = null;
  hospitals.remove();
  roads.setStyle(roadStyle);
  $('reach-key').hidden = true;
}
$('reach').onclick = () => setReach(!reach);

const ranks = L.layerGroup();
const criticalRoads = Promise.all([fetch('/critical').then(r => r.json()), loaded]).then(([list]) => {
  $('critical-list').innerHTML = '<b>Worst roads to lose</b><div>Click one to close or reopen it</div>';
  list.forEach((road, i) => {
    const layer = layers.get(road.id), points = layer.getLatLngs();
    const k = Math.floor((points.length - 1) / 2);
    const middle = L.latLngBounds(points[k], points[k + 1]).getCenter();
    const effects = [];
    if (road.cut_off_km) effects.push(`${road.cut_off_km} km with no route`);
    if (road.slower_km) effects.push(`${road.slower_km} km slower by ${road.extra_minutes} min on average`);
    const button = document.createElement('button');
    button.dataset.id = road.id;
    button.textContent = `${i + 1}. ${layer.feature.properties.name}: ${effects.join(', ') || 'small delays'}`;
    button.setAttribute('aria-pressed', closed.has(road.id));
    const toggle = () => {
      if (!reach) setReach(true);
      toggleRoad(layer);
      if (!map.getBounds().contains(middle)) map.panTo(middle);
    };
    button.onclick = toggle;
    $('critical-list').append(button);
    L.marker(middle, {title: button.textContent,
      icon: L.divIcon({className: 'rank', html: i + 1, iconSize: [18, 18]})}).on('click', toggle).addTo(ranks);
  });
  return list;
});

$('critical').onclick = async () => {
  const on = $('critical').getAttribute('aria-pressed') !== 'true';
  $('critical').setAttribute('aria-pressed', on);
  const list = await criticalRoads;
  if (on !== ($('critical').getAttribute('aria-pressed') === 'true')) return;  // clicked again
  critical.clear();
  if (on) list.forEach(road => {
    road.similar.forEach(id => critical.set(id, 4));
    critical.set(road.id, 7);
  });
  if (on) ranks.addTo(map); else ranks.remove();
  roads.setStyle(roadStyle);
  $('critical-list').hidden = !on;
};

async function showRoute() {
  const current = ++request, [from, to] = trip;
  const query = new URLSearchParams({lat1: from.lat, lon1: from.lng, lat2: to.lat, lon2: to.lng});
  addClosed(query);
  const response = await fetch('/route?' + query);
  const route = await response.json();
  if (current !== request) return;  // a newer click has replaced this one
  drawn.clearLayers();
  dot(from, '#15803d'); dot(to, '#b91c1c');
  if (!response.ok) { say(route.detail); return; }
  const {normal} = route;
  const detour = JSON.stringify(route.coords) !== JSON.stringify(normal.coords);
  if (detour) line(normal.coords, {color: '#6b7280', weight: 5, opacity: .7, dashArray: '2 9'});
  line(route.coords, {color: '#2563eb', weight: 6, opacity: .8});
  let message = `${route.km} km, about ${route.minutes} min.`;
  if (detour) message += ` Detour: +${(route.minutes - normal.minutes).toFixed(1)} min`
    + ` (normally ${normal.km} km, ${normal.minutes} min).`;
  else if (closed.size) message += ' Not affected by the closures.';
  say(message + (closing ? '' : ' Click to start again.'));
}

map.on('click', e => {
  if (closing) { clickRoad(e.latlng); return; }
  if (!start) {
    request++; trip = null; start = e.latlng;
    drawn.clearLayers(); dot(start, '#15803d');
    say('Click an end point');
    return;
  }
  trip = [start, e.latlng]; start = null;
  showRoute();
});
</script></body></html>"""


if __name__ == "__main__":
    town = add_segment_ids(add_times(load_graph()))
    print(f"Loaded {len(town.nodes)} junctions and {len(town.edges)} road segments")
    print("Ranking critical roads...")
    uvicorn.run(create_app(town, load_hospitals()), host="127.0.0.1", port=8000)
