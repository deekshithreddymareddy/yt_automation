"""The map card (EDIT_HOOKS.md H9, EDIT_STYLE.md MP1-MP6): from the region to the place, drawn only from real map data.

The data is Natural Earth (public domain: no permission and no credit needed; the card prints one all the same). It is
read from assets/map/ and is optional: without the needed file map_card returns None and the video keeps its pictures. It
appeared there on 2026-12-22 (assets/map/README.txt). To put it back, save these files there as they are (no unpacking):

    ne_10m_land.zip                         3.3 MB  needed   https://naciscdn.org/naturalearth/10m/physical/ne_10m_land.zip
    SR_HR.zip                                44 MB  wanted   https://naciscdn.org/naturalearth/10m/raster/SR_HR.zip
    ne_10m_rivers_lake_centerlines.zip      2.1 MB  wanted   https://naciscdn.org/naturalearth/10m/physical/ne_10m_rivers_lake_centerlines.zip
    ne_10m_lakes.zip                        2.3 MB  wanted   https://naciscdn.org/naturalearth/10m/physical/ne_10m_lakes.zip
    ne_10m_admin_0_boundary_lines_land.zip  1.0 MB  optional https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_boundary_lines_land.zip

(The five addresses answered on 2026-12-22; only their headers were asked for.) Without SR_HR (shaded relief) the land is
flat; without the others they are simply not drawn. An unpacked .shp or .tif, or the same layer as .geojson, works too.

Natural Earth knows coasts, rivers and mountains, not villages: a place's own latitude and longitude come from the
caller (the story's Wikipedia article), never from here. Its borders are today's, so they are left out of an older story,
and a border it calls disputed, indefinite or a line of control is never drawn: the card takes no side.
"""
from __future__ import annotations

import functools
import io
import json
import logging
import math
from pathlib import Path
import struct
import zipfile

import cv2
import numpy as np
from PIL import Image

from local_runtime import ROOT

from .cards import (CAPTION_TOP, HEIGHT, SAFE_X, SAFE_Y, WIDTH, CardError, Text, _blend, _made, bar, contrast, dot, ease_in_out,
                    ease_out, film, font, look_of)
from .editstyle import get

log = logging.getLogger(__name__)

MAP_FOLDER = ROOT / 'assets' / 'map'
_BASE = 'https://naciscdn.org/naturalearth/10m/'
MAP_FILES = {
    'land': {'file': 'ne_10m_land', 'url': _BASE + 'physical/ne_10m_land.zip', 'needed': True, 'bytes': 3_269_070},
    'relief': {'file': 'SR_HR', 'url': _BASE + 'raster/SR_HR.zip', 'needed': False, 'bytes': 44_367_365},
    'rivers': {'file': 'ne_10m_rivers_lake_centerlines', 'url': _BASE + 'physical/ne_10m_rivers_lake_centerlines.zip',
               'needed': False, 'bytes': 2_079_507},
    'lakes': {'file': 'ne_10m_lakes', 'url': _BASE + 'physical/ne_10m_lakes.zip', 'needed': False, 'bytes': 2_349_685},
    'borders': {'file': 'ne_10m_admin_0_boundary_lines_land',
                'url': _BASE + 'cultural/ne_10m_admin_0_boundary_lines_land.zip', 'needed': False, 'bytes': 1_036_202},
}
CREDIT = 'Map: Natural Earth'
MODERN = 2012  # The first year whose borders are the ones in the file.
EARTH = 6371.0
WIDE_KM = 3600.0  # How much of the world the card opens on, left to right.
CLOSE_KM = 620.0  # Never closer: the relief is about 1.5 km a dot, and the coast is drawn for this scale.
TRAVEL_KM = 190.0  # A travelling map may come closer: a day's walk or a crossing must be seen as a way, not as a dot.


def map_ready(folder: Path | None = None) -> bool:
    """True when the map data the card needs is on this computer."""
    return find_layer('land', folder) is not None


def find_layer(layer: str, folder: Path | None = None) -> Path | None:
    folder, name = Path(folder or MAP_FOLDER), MAP_FILES[layer]['file']
    for ending in ('.tif', '.zip') if layer == 'relief' else ('.shp', '.zip', '.geojson'):
        for path in (folder / (name + ending), folder / name / (name + ending)):
            if path.is_file() and path.stat().st_size > 0:
                return path
    return None


def later_reservoirs(path: Path, year: int | None) -> frozenset:
    """The numbers of the records in the lakes file that are reservoirs not yet there in the story's year (the file knows
    when most dams closed). One with no known year is left out too, unless the story is recent."""
    found = set()
    if year is None:
        return frozenset()
    for number, row in enumerate(_records(path, 'featurecla', 'year')):
        try:
            since = int(float(row[1]))
        except ValueError:
            since = 0
        if row[0].lower() == 'reservoir' and (since > year or (since <= 0 and year < MODERN)):
            found.add(number)
    return frozenset(found)


def disputed_borders(path: Path) -> frozenset:
    """The numbers of the records in the borders file that are not an agreed border between two countries."""
    return frozenset(number for number, (kind,) in enumerate(_records(path, 'featurecla'))
                     if not kind.lower().startswith('international boundary'))


def _records(path: Path, *names: str) -> list[tuple[str, ...]]:
    """These fields of every record in the table that comes with a shapefile ('' for a field it lacks), or [] without one."""
    path = Path(path)
    if path.suffix == '.geojson':
        return []
    try:
        if path.suffix == '.zip':
            with zipfile.ZipFile(path) as packed:
                data = packed.read(next(name for name in packed.namelist() if name.lower().endswith('.dbf')))
        else:
            data = path.with_suffix('.dbf').read_bytes()
        count, head, size = struct.unpack('<IHH', data[4:12])
        fields, at = {}, 1
        for place in range(32, head - 1, 32):
            if data[place] == 13:
                break
            fields[data[place:place + 11].split(b'\0')[0].decode('latin-1').lower()] = (at, at + data[place + 16])
            at += data[place + 16]
        rows = [data[head + number * size:head + (number + 1) * size] for number in range(count)]
        return [tuple(row[slice(*fields[name])].decode('utf-8', 'replace').strip(' \0') if name in fields else '' for name in names)
                for row in rows]
    except (OSError, StopIteration, struct.error, IndexError, zipfile.BadZipFile):
        log.info('%s has no table that can be read', path.name)
        return []


def read_shapes(path: Path, skip=frozenset()) -> list[np.ndarray]:
    """Every line or ring of a shapefile (.shp, or in its .zip) or GeoJSON, as arrays of (longitude, latitude).
    skip: numbers of the shapefile's records to leave out."""
    path = Path(path)
    if path.suffix == '.geojson':
        shapes = []

        def walk(node) -> None:
            if node and isinstance(node[0], (list, tuple)) and node[0] and isinstance(node[0][0], (int, float)):
                shapes.append(np.array([point[:2] for point in node], np.float64))
            else:
                for part in node or ():
                    if isinstance(part, (list, tuple)) and part and isinstance(part[0], (list, tuple)):
                        walk(part)

        for feature in json.loads(path.read_text(encoding='utf-8')).get('features') or ():
            walk((feature.get('geometry') or {}).get('coordinates') or [])
        return shapes
    if path.suffix == '.zip':
        with zipfile.ZipFile(path) as packed:
            data = packed.read(next(name for name in packed.namelist() if name.lower().endswith('.shp')))
    else:
        data = path.read_bytes()
    if len(data) < 100 or struct.unpack('>i', data[:4])[0] != 9994:
        raise CardError(f'{path.name} is not a shapefile')
    shapes, at, number = [], 100, -1
    while at + 12 <= len(data):
        size = struct.unpack('>i', data[at + 4:at + 8])[0] * 2
        body, at, number = data[at + 8:at + 8 + size], at + 8 + size, number + 1
        if number in skip or len(body) < 44 or struct.unpack('<i', body[:4])[0] % 10 not in (3, 5):  # Lines and polygons, also with height.
            continue
        parts, points = struct.unpack('<2i', body[36:44])
        starts = list(struct.unpack(f'<{parts}i', body[44:44 + 4 * parts])) + [points]
        flat = np.frombuffer(body, '<f8', 2 * points, 44 + 4 * parts).reshape(-1, 2)
        shapes += [flat[a:b].copy() for a, b in zip(starts, starts[1:]) if b - a >= 2]
    return shapes


@functools.lru_cache(maxsize=8)
def _layer(path: str, changed: float, skip: frozenset = frozenset()) -> list[tuple[np.ndarray, tuple]]:
    return [(shape, (*shape.min(axis=0), *shape.max(axis=0))) for shape in read_shapes(Path(path), skip)]


class Flat:
    """The world laid flat around one point (Lambert's azimuthal equal-area projection), in kilometres: x east, y
    south. Near the middle nothing is stretched, at any latitude."""

    def __init__(self, longitude: float, latitude: float):
        self.lon, self.lat = math.radians(longitude), math.radians(latitude)

    def place(self, points) -> np.ndarray:
        points = np.radians(np.asarray(points, np.float64).reshape(-1, 2))
        lon, lat = points[:, 0] - self.lon, points[:, 1]
        inner = 1 + math.sin(self.lat) * np.sin(lat) + math.cos(self.lat) * np.cos(lat) * np.cos(lon)
        k = EARTH * np.sqrt(2 / np.maximum(inner, 1e-6))
        return np.stack([k * np.cos(lat) * np.sin(lon),
                         -k * (math.cos(self.lat) * np.sin(lat) - math.sin(self.lat) * np.cos(lat) * np.cos(lon))], axis=1)

    def back(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = -y
        away = np.maximum(np.hypot(x, y), 1e-9)
        turn = 2 * np.arcsin(np.minimum(1.0, away / (2 * EARTH)))
        lat = np.arcsin(np.clip(np.cos(turn) * math.sin(self.lat) + y * np.sin(turn) * math.cos(self.lat) / away, -1, 1))
        lon = self.lon + np.arctan2(x * np.sin(turn), away * math.cos(self.lat) * np.cos(turn)
                                    - y * math.sin(self.lat) * np.sin(turn))
        return np.degrees(lon), np.degrees(lat)


def clip_ring(ring: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    """A ring cut to a box (left, top, right, bottom), without loops over its points (some coasts have 100,000)."""
    for axis, limit, side in ((0, box[0], 1), (1, box[1], 1), (0, box[2], -1), (1, box[3], -1)):
        if len(ring) < 3:
            return ring[:0]
        inside = (ring[:, axis] - limit) * side >= 0
        if inside.all():
            continue
        after = np.roll(ring, -1, axis=0)
        crosses = inside != np.roll(inside, -1)
        span = after[:, axis] - ring[:, axis]
        part = np.where(crosses, (limit - ring[:, axis]) / np.where(span == 0, 1, span), 0)
        cut = ring + (after - ring) * part[:, None]
        both = np.stack([ring, cut], axis=1).reshape(-1, 2)
        ring = both[np.stack([inside, crosses], axis=1).reshape(-1)]
    return ring


def thin(line: np.ndarray, step: float) -> np.ndarray:
    """The line without points closer together than step."""
    if len(line) < 4:
        return line
    along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    keep = np.concatenate([[True], np.floor(along[1:] / step) != np.floor(along[:-1] / step)])
    keep[-1] = True
    return line[keep]


def shapes_near(path: Path, flat: Flat, reach: float, *, closed: bool, step: float,
                skip: frozenset = frozenset()) -> list[np.ndarray]:
    """The layer's shapes within `reach` km of the middle, laid flat, cut to that square and thinned to `step` km."""
    # How far that is in degrees, with room to spare; all longitudes when a pole is near.
    lat = math.degrees(flat.lat)
    up = math.degrees(reach * 1.5 / EARTH) + 2
    side = 180.0 if abs(lat) + up > 85 else min(180.0, up / max(0.05, math.cos(math.radians(min(85.0, abs(lat) + up)))))
    middle, found = math.degrees(flat.lon), []
    for shape, (left, low, right, high) in _layer(str(path), path.stat().st_mtime, skip):
        if high < lat - up or low > lat + up:
            continue
        if not any(right >= middle + turn - side and left <= middle + turn + side for turn in (-360, 0, 360)):
            continue
        if closed and right - left > 170:  # A continent: cut in degrees first, or its far side would fold over.
            shape = clip_ring(shape, (max(-180.0, middle - side), max(-89.0, lat - up), min(180.0, middle + side),
                                      min(89.0, lat + up)))
            if len(shape) < 3:
                continue
        placed = flat.place(shape)
        if closed:
            placed = clip_ring(placed, (-reach, -reach, reach, reach))
            if len(placed) >= 3:
                found.append(thin(placed, step))
            continue
        near = (np.abs(placed) < reach).all(axis=1)
        for run in np.split(np.arange(len(placed)), np.flatnonzero(np.diff(near.astype(int))) + 1):
            if len(run) >= 2 and near[run[0]]:
                found.append(thin(placed[run], step))
    return found


def relief(path: Path, flat: Flat, reach_x: float, reach_y: float, wide: int, high: int) -> np.ndarray:
    """The shaded relief around the middle, laid flat: grey, wide x high for 2 reach_x by 2 reach_y km."""
    x, y = np.meshgrid(np.linspace(-reach_x, reach_x, wide), np.linspace(-reach_y, reach_y, high))
    lon, lat = flat.back(x, y)
    limit, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, None  # The whole world in one picture: known, not a trick.
    try:
        if path.suffix == '.zip':
            with zipfile.ZipFile(path) as packed:
                name = next(name for name in packed.namelist() if name.lower().endswith(('.tif', '.tiff')))
                world = Image.open(io.BytesIO(packed.read(name)))
        else:
            world = Image.open(path)
        with world:
            across, down = world.width / 360, world.height / 180
            columns, rows = (lon + 180) * across - 0.5, (90 - lat) * down - 0.5
            left, right = int(columns.min()) - 3, int(columns.max()) + 4
            top, bottom = max(0, int(rows.min()) - 3), min(world.height, int(rows.max()) + 4)
            left, right = max(0, left), min(world.width, right)  # A map over the date line keeps flat land at its edge.
            part = np.asarray(world.crop((left, top, right, bottom)).convert('L'))
    finally:
        Image.MAX_IMAGE_PIXELS = limit
    return cv2.remap(part, np.float32(columns - left), np.float32(rows - top), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _checked(places) -> list[dict]:
    good = []
    for row in places or ():
        try:
            lat, lon = float(row['lat']), float(row['lon'])
        except (KeyError, TypeError, ValueError):
            raise CardError(f'{row.get("name") if isinstance(row, dict) else row!r} has no coordinates') from None
        if not (-85 <= lat <= 85 and -180 <= lon <= 180) or not str(row.get('name') or '').strip():
            raise CardError(f'Not a place: {row!r}')
        good.append({**row, 'name': ' '.join(str(row['name']).split()), 'lat': lat, 'lon': lon, 'at': float(row.get('at') or 0.0)})
    return good


def map_card(places: list[dict], route, seconds: float, style: dict | None, output, *, folder: Path | None = None,
             year: int | None = None, areas=(), seed: int = 0, travel: bool = False) -> dict | None:
    """From the region to the place, each name appearing as it is said.

    places: {'name', 'lat', 'lon', 'at': seconds from the card's start when it is said} (three at most); the last one is
    where the story happens. route: the numbers of the places a line is drawn through ([0, 1, 2]), or None; it is dashed,
    because it joins the places and is not the road. year: the story's; older than MODERN means no borders, and
    reservoirs filled later are left out. areas: at
    most two wide names with no marker ({'name': 'Ural Mountains', 'lat', 'lon'}).
    travel: a told story's map. It opens near the first place, already close, and the camera goes along with the end of the
    line as our person does; it needs a route.
    None without a style, or when the map data is not on this computer: a map is never painted."""
    if style is None:
        return None
    land = find_layer('land', folder)
    if land is None:
        return None
    places = _checked(places)
    if any(place['at'] > seconds - 1.0 for place in places):
        raise CardError('A name would come as the card ends')
    most = int(get(style, 'long.maps.labels_max', 3))
    if not 1 <= len(places) <= most:
        raise CardError(f'A map shows 1 to {most} places')
    look = look_of(style)
    target = places[-1]
    lon = np.radians([place['lon'] for place in places])
    middle = math.degrees(math.atan2(np.sin(lon).mean(), np.cos(lon).mean()))
    flat = Flat(middle, float(np.mean([place['lat'] for place in places])))
    spots = flat.place([[place['lon'], place['lat']] for place in places])
    aspect = WIDTH / HEIGHT
    spread_x, spread_y = np.ptp(spots[:, 0]), np.ptp(spots[:, 1])
    travel = travel and bool(route) and len(places) > 1
    close = float(max(TRAVEL_KM if travel else CLOSE_KM, spread_x * 1.75, spread_y * 1.75 * aspect))
    wide = close * 1.3 if travel else min(9000.0, max(WIDE_KM, close * 2.6))
    if close > 7000:
        raise CardError('These places are too far apart for one map')
    # The places sit a little above the middle: the subtitles need the lower part. One place alone sits left of it.
    aim_close = np.array([(spots[:, 0].max() + spots[:, 0].min()) / 2 + (close * 0.06 if len(places) == 1 else 0),
                          (spots[:, 1].max() + spots[:, 1].min()) / 2 + close / aspect * 0.045])
    aim_wide = aim_close * 0.35
    zoom_low, zoom_high = get(style, 'long.maps.zoom_s', [1.5, 3.0])
    zoom = min(float(zoom_high), max(float(zoom_low), seconds * 0.38))
    begin = 0.35
    reach = wide * 0.62
    step = close / WIDTH * 0.9
    land_shapes = shapes_near(land, flat, reach, closed=True, step=step)
    if not land_shapes:
        raise CardError('There is no land near these places in the map data')
    layers = {}
    for name in ('lakes', 'rivers', 'borders'):
        path = find_layer(name, folder)
        # Borders only from a file whose table says which are disputed.
        if path is not None and (name != 'borders' or (year is not None and year >= MODERN and _records(path, 'featurecla'))):
            layers[name] = shapes_near(path, flat, reach, closed=name == 'lakes', step=step,
                                       skip=later_reservoirs(path, year) if name == 'lakes' else
                                       disputed_borders(path) if name == 'borders' else frozenset())
    # Thinner copies for the wide view: the same coast in a fifth of the points.
    rough = {'land': [thin(shape, step * 4) for shape in land_shapes],
             **{name: [thin(shape, step * 4) for shape in shapes] for name, shapes in layers.items()}}
    layers['land'] = land_shapes
    extent = [float(np.ptp(shape, axis=0).max()) for shape in layers.get('lakes', ())]  # Kilometres; the same order in rough.
    for use in (layers, rough):  # The same outlines closed, for their lines.
        for name in ('land', 'lakes'):
            use[name + '_edge'] = [np.vstack([shape, shape[:1]]) for shape in use.get(name, ())]
    boxes = {id(shapes): np.array([[*shape.min(axis=0), *shape.max(axis=0)] for shape in shapes]).reshape(-1, 4)
             for use in (layers, rough) for shapes in use.values()}
    hills = find_layer('relief', folder)
    slopes = []
    if hills is not None:
        for across in (wide * 1.10, close * 1.35):
            grey = relief(hills, flat, across * 0.62, across * 0.62 / aspect * 1.12, 2200, 1386).astype(np.float32)
            grey = (grey - float(np.median(grey))) / 60.0
            slopes.append((across * 0.62, across * 0.62 / aspect * 1.12, np.clip(grey, -1.2, 1.2)))
    ground = np.float32(look['plate'][::-1]) * 0.60 + np.float32(look['glow'][::-1]) * 0.62
    water = np.float32(look["plate"][::-1]) * 0.68
    river = tuple(float(value) for value in (np.float32(look['glow'][::-1]) * 1.15 + np.float32([14, 6, 0])))
    coast = tuple(float(value) for value in np.float32(look['soft'][::-1]) * 0.85)
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    falloff = 1 - 0.42 * np.clip(np.hypot((x / WIDTH - 0.5) * 1.05, (y / HEIGHT - 0.5) * 0.95) - 0.25, 0, 1) / 0.45
    falloff = cv2.merge([np.uint8(np.clip(falloff, 0, 1) * 255)] * 3)
    names = []
    for index, place in enumerate(places):
        main = place is target
        names.append(Text(place['name'].upper(), font('data', 50 if main else 42, 600 if main else 460, 100), look['ink'], 0, 0,
                          track=2.5, shade=0.95))
    zones = [Text(str(area['name']).upper(), font('data', 40, 350, 100), look['soft'], 0, 0, track=14, shade=0.5)
             for area in list(areas)[:2]]
    zone_spots = flat.place([[float(area['lon']), float(area['lat'])] for area in list(areas)[:2]]) if zones else []
    credit = Text(CREDIT, font('data', 28, 400, 100), look['soft'], SAFE_X, SAFE_Y + 24, shade=0.5)

    going: dict = {}  # The route in time, once it is known: where the end of the line is (a travelling map looks there).

    def view(at: float) -> tuple[float, np.ndarray]:
        """Pixels a kilometre, and the kilometre point in the middle of the screen."""
        if going:
            low, high = going['times'][0], going['times'][-1]
            share = ease_in_out((at - low + 0.5) / (high - low + 1.2))  # Before the line and after it, never with a jerk.
            place = np.array([np.interp(share * going['lengths'][-1], going['lengths'], going['line'][:, axis]) for axis in (0, 1)])
            across = close * (1.10 - 0.10 * share) * (1 - 0.003 * at)
            return WIDTH / across, aim_close + (place - aim_close) * 0.38 + np.array([0, across / aspect * 0.03])
        go = ease_in_out((at - begin) / zoom)
        # The width shrinks by the same share each moment, so the zoom looks even; then a slow creep that never stops.
        across = wide * (close / wide) ** go * (1 - 0.0045 * at)
        share = (wide - across) / (wide - close)
        return WIDTH / across, aim_wide + (aim_close - aim_wide) * min(1.0, share)

    def on_screen(points, scale: float, aim: np.ndarray) -> np.ndarray:
        return (np.asarray(points) - aim) * scale + np.array([WIDTH / 2, HEIGHT / 2])

    def seen(shapes: list, scale: float, aim: np.ndarray) -> list[int]:
        """The numbers of the shapes with any part on the screen: most of a continent's islands are never looked at twice."""
        box = (boxes[id(shapes)] - np.tile(aim, 2)) * scale + np.array([WIDTH / 2, HEIGHT / 2] * 2)
        return np.flatnonzero((box[:, 2] > -60) & (box[:, 0] < WIDTH + 60) & (box[:, 3] > -60) & (box[:, 1] < HEIGHT + 60)).tolist()

    line = None
    if route:
        stops = [int(number) for number in route]
        if len(stops) < 2 or any(not 0 <= number < len(places) for number in stops):
            raise CardError('A route joins at least two of the places')
        line = spots[stops]
        # The line reaches each place as its name is said, and never leaves before the map stands still.
        low, high = get(style, 'long.maps.route_draw_s', [2.0, 4.0])
        first = 0.5 if travel else max(begin + zoom * 0.72, places[stops[0]]['at'])
        if travel:  # Slowly, all the time there is: the way itself is what this map shows.
            low, high = max(float(low), seconds - 2.4), max(float(high), seconds - 2.0)
        last = min(seconds - 1.0, max(first + float(low), min(first + float(high), places[stops[-1]]['at'])))
        moments = [max(first, min(last, places[number]['at'])) for number in stops]
        moments[0], moments[-1] = first, last
        if any(b <= a for a, b in zip(moments, moments[1:])):
            moments = list(np.linspace(first, last, len(stops)))
        lengths = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
        if travel:
            going.update(times=moments, lengths=lengths, line=line)

    # Where each name stands: beside its marker, on the side with room, clear of the other names and the screen's edge.
    scale_end, aim_end = view(seconds)
    ends = on_screen(spots, scale_end, aim_end)
    taken, sides = [], [None] * len(places)
    drawn_way = on_screen(line, scale_end, aim_end) if travel else ()
    way = [point for a, b in zip(drawn_way, drawn_way[1:]) for point in np.linspace(a, b, 90)[2:-2]]
    for index in sorted(range(len(places)), key=lambda number: places[number] is not target):
        for dx, dy in ((30, 16), (-30 - names[index].width, 16), (-names[index].width / 2, -40), (-names[index].width / 2, 70)):
            left, base = ends[index][0] + dx, ends[index][1] + dy
            box = (left - 14, base - 48, left + names[index].width + 14, base + 16)
            if box[0] < SAFE_X * 0.6 or box[2] > WIDTH - SAFE_X * 0.6 or box[1] < 120 or box[3] > CAPTION_TOP - 10:
                continue
            if any(box[0] < other[2] and box[2] > other[0] and box[1] < other[3] and box[3] > other[1] for other in taken):
                continue
            if any(box[0] - 12 < spot[0] < box[2] + 12 and box[1] < spot[1] < box[3] for number, spot in enumerate(ends)
                   if number != index):
                continue
            if any(box[0] < x < box[2] and box[1] < y < box[3] for x, y in way):
                continue  # The line would run through the name.
            sides[index] = (dx, dy)
            taken.append(box)
            break
        else:
            raise CardError(f'There is no room for the name {places[index]["name"]}')
    def crossed(zone: Text, spot) -> bool:
        """A wide name that would lie on a name, a marker or the route is left out."""
        at_end = on_screen([spot], scale_end, aim_end)[0]
        box = (at_end[0] - zone.width / 2 - 20, at_end[1] - 50, at_end[0] + zone.width / 2 + 20, at_end[1] + 20)
        points = np.vstack([np.linspace(a, b, 60) for a, b in zip(ends, ends[1:])]) if route and len(ends) > 1 else ends
        return (box[0] < 60 or box[2] > WIDTH - 60 or box[1] < 110 or box[3] > CAPTION_TOP - 90
                or any(box[0] < other[2] and box[2] > other[0] and box[1] < other[3] and box[3] > other[1] for other in taken)
                or any(box[0] < x < box[2] and box[1] < y < box[3] for x, y in points))

    kept = [(zone, spot) for zone, spot in zip(zones, zone_spots) if not crossed(zone, spot)]
    def strokes(frame: np.ndarray, shapes, scale: float, aim, colour, thick: int, strength: float) -> np.ndarray:
        over, drawn = frame.copy(), []
        for shape in shapes:
            points = on_screen(shape, scale, aim)
            near = ((points > -60) & (points < (WIDTH + 60, HEIGHT + 60))).all(axis=1)
            if near.all():
                drawn.append(np.int32(np.round(points * 16)))
            elif near.any():  # Only the parts on the screen, each with one point beyond its ends.
                near[1:-1] |= near[2:] | near[:-2]
                drawn += [np.int32(np.round(points[run] * 16)) for run in
                          np.split(np.arange(len(points)), np.flatnonzero(np.diff(near.astype(np.int8))) + 1)
                          if near[run[0]] and len(run) > 1]
        cv2.polylines(over, drawn, False, colour, thick, cv2.LINE_AA, 4)
        return cv2.addWeighted(over, strength, frame, 1 - strength, 0)

    def paint(gain: np.ndarray, colour) -> np.ndarray:
        return cv2.merge([cv2.convertScaleAbs(gain, alpha=float(value)) for value in colour])

    dither = np.random.default_rng(seed + 5).normal(0, 0.016, (HEIGHT, WIDTH)).astype(np.float32)  # No banding.

    def frame(at: float) -> np.ndarray:
        scale, aim = view(at)
        near = ease_in_out((at - begin) / zoom)
        use = layers if near > 0.55 else rough
        mask = np.zeros((HEIGHT, WIDTH), np.uint8)
        frame_box = (-40.0, -40.0, WIDTH + 40.0, HEIGHT + 40.0)
        rings = [clip_ring(on_screen(use['land'][number], scale, aim), frame_box) for number in seen(use['land'], scale, aim)]
        # All in one call: a ring inside another is a hole (the Caspian Sea is one in the land file).
        cv2.fillPoly(mask, [np.int32(np.round(ring * 16)) for ring in rings if len(ring) >= 3], 255, cv2.LINE_AA, 4)
        lakes = [(number, extent[number] * scale) for number in (seen(use['lakes'], scale, aim) if 'lakes' in use else ())
                 if extent[number] * scale > 10]
        for number, size in lakes:  # One by one: a lake inside a lake's box must not turn into land. Specks fade in as they grow.
            cv2.fillPoly(mask, [np.int32(np.round(on_screen(use['lakes'][number], scale, aim) * 16))], int(255 * max(0.0, 1 - (size - 10) / 14)),
                         cv2.LINE_AA, 4)
        light = None
        for number, (half_x, half_y, grey) in enumerate(slopes):
            share = 1.0 if number == 0 else min(1.0, max(0.0, (near - 0.45) / 0.4))
            if share <= 0 or (number == 0 and near >= 0.85):  # The near relief covers the far one by then.
                continue
            grow_x, grow_y = scale * 2 * half_x / grey.shape[1], scale * 2 * half_y / grey.shape[0]
            corner = on_screen([[-half_x, -half_y]], scale, aim)[0]
            shaped = cv2.warpAffine(grey, np.float32([[grow_x, 0, corner[0]], [0, grow_y, corner[1]]]), (WIDTH, HEIGHT),
                                    borderMode=cv2.BORDER_REPLICATE)
            light = shaped if light is None else cv2.addWeighted(light, 1 - share, shaped, share, 0)
        # The land is a little darker along its coast, and the water a little lighter.
        small = cv2.GaussianBlur(cv2.resize(mask, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA).astype(np.float32),
                                 (0, 0), 3.5)
        inner = cv2.resize(small, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR) / 255
        earth = 0.72 + 0.28 * inner
        if light is not None:
            earth *= 1 + 0.62 * light
        above = cv2.merge([mask] * 3)
        now = cv2.add(cv2.multiply(paint(earth + dither, ground), above, scale=1 / 255),
                      cv2.multiply(paint(0.86 + 0.5 * inner + dither * 2, water), 255 - above, scale=1 / 255))
        if 'rivers' in use and near > 0.35:
            now = strokes(now, [use['rivers'][number] for number in seen(use['rivers'], scale, aim)], scale, aim, river, 2, 0.8 * min(1.0, (near - 0.35) / 0.4))
        if 'borders' in use:
            now = strokes(now, [use['borders'][number] for number in seen(use['borders'], scale, aim)], scale, aim, coast, 2, 0.5)
        # The coast's line; the square the land was cut to is outside the screen.
        now = strokes(now, [use['land_edge'][number] for number in seen(use['land'], scale, aim)], scale, aim, coast, 2, 0.62)
        for low, high, strength in ((24, 48, 0.14), (48, 1e9, 0.30)):  # A lake's edge is quieter than the sea's.
            edge = [use['lakes_edge'][number] for number, size in lakes if low < size <= high]
            if edge:
                now = strokes(now, edge, scale, aim, coast, 2, strength)
        now = cv2.multiply(now, falloff, scale=1 / 255)
        for zone, spot in kept:
            here = on_screen([spot], scale, aim)[0]
            zone.draw(now, 0.75 * ease_out((at - begin - zoom * 0.6) / 0.8), here[0] - zone.width / 2, here[1])
        here = on_screen(spots, scale, aim)
        if line is not None:
            done = float(np.interp(at, moments, lengths))
            if at > moments[0]:
                on = on_screen(line, scale, aim)
                dash, gap = 15.0 / scale, 11.0 / scale
                left, top = np.int32(np.floor(on.min(axis=0))) - 24
                size = np.int32(np.ceil(on.max(axis=0))) + 24 - (left, top)
                sheet = np.zeros((size[1], size[0]), np.uint8)
                start = 0.0
                while start < done:
                    stop = min(done, start + dash)
                    ends_now = [[np.interp(place, lengths, on[:, axis]) for axis in (0, 1)] for place in (start, stop)]
                    cv2.line(sheet, *(tuple(int(round((value - edge) * 16)) for value, edge in zip(end, (left, top))) for end in ends_now), 255, 5, cv2.LINE_AA, 4)
                    start += dash + gap
                soft = cv2.GaussianBlur(sheet, (0, 0), 5).astype(np.float32) / 255
                _blend(now, soft, (0, 0, 0), left, top, 0.7)
                _blend(now, sheet.astype(np.float32) / 255, look['ink'], left, top, 0.92)
                if travel and done < lengths[-1] - 1e-6:  # Where our person is now.
                    tip = [float(np.interp(done, lengths, on[:, axis])) for axis in (0, 1)]
                    dot(now, *tip, 19, look['ink'], 0.22)
                    dot(now, *tip, 7, look['ink'], 1.0)
        for index, place in enumerate(places):
            come = ease_out((at - place['at'] + 0.12) / 0.45)
            if place is target and not travel:  # The place itself is marked from the start: the camera is going there.
                mark = ease_out((at - 0.15) / 0.5)
                wave = (at - max(begin + zoom, place['at'])) / 1.3
                if 0 < wave < 1:  # One slow ring as the camera arrives. Once.
                    dot(now, *here[index], 14 + 46 * ease_out(wave), look['accent'], 0.75 * (1 - wave), ring=3.0)
                dot(now, *here[index], 17, (0, 0, 0), 0.45 * mark)
                dot(now, *here[index], 12, look['ink'], mark)
                dot(now, *here[index], 9, look['accent'], mark)
            else:
                dot(now, *here[index], 12, (0, 0, 0), 0.45 * come)
                dot(now, *here[index], 8, look['ink'], come)
            dx, dy = sides[index]
            names[index].draw(now, come, here[index][0] + dx, here[index][1] + dy)
        shown = ease_out((at - 0.4) / 0.6)
        credit.draw(now, shown)
        _scale_bar(now, scale, look, ease_out((at - begin - zoom * 0.9) / 0.6))
        return now

    # A map that is mostly sea is lit until it is no darker than the style's darkest shot (GR3), at its start and its end.
    dark = float(get(style, 'long.grade.mean_luma', [35, 170])[0]) + 3
    for _ in range(4):
        checked = frame(max(0.0, seconds))
        if min(cv2.cvtColor(shown_, cv2.COLOR_BGR2GRAY).mean() for shown_ in (checked, frame(0.0))) >= dark:
            break
        water = water * 1.2
    least = math.inf
    for index, name in enumerate(names):
        dx, dy = sides[index]
        x0, base = ends[index][0] + dx, ends[index][1] + dy
        strip = checked[max(0, round(base + 6)):round(base + 16), max(0, round(x0)):round(x0 + name.width)]
        if strip.size:
            least = min(least, contrast(look['ink'], strip))
    film(output, seconds, frame)
    return _made('map_card', output, seconds, reason='map', text=' / '.join(place['name'] for place in places),
                 contrast=round(least, 2), captions='keep', source=CREDIT,
                 boxes=[tuple(round(value) for value in box) for box in taken] + [credit.box()])


def _scale_bar(frame: np.ndarray, scale: float, look: dict, amount: float) -> None:
    """A length anyone can check: 50, 100, 200, 500 km..., about a tenth of the screen."""
    if amount <= 0:
        return
    size = max((value for value in (10, 20, 50, 100, 200, 500, 1000) if value * scale <= 260), default=10)
    x, y = SAFE_X, CAPTION_TOP - 40
    bar(frame, x, y, size * scale, 3, look['ink'], 0.85 * amount)
    for end in (x, x + size * scale - 3):
        bar(frame, end, y - 9, 3, 12, look['ink'], 0.85 * amount)
    _scale_text(size, tuple(look['ink'])).draw(frame, amount)


@functools.lru_cache(maxsize=16)
def _scale_text(size: int, ink: tuple) -> Text:
    return Text(f'{size} km', font('data', 32, 400, 100), ink, SAFE_X, CAPTION_TOP - 62, shade=0.8)

