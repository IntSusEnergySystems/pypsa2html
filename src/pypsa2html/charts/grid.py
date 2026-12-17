"""Interactive electricity-grid sections of the maps page (D26, D27).

Four sections, all fed by :func:`pypsa2html.extract.grid.grid_tables`:

``congestion_map``
    Every transmission branch on a zoomable map: width = usable capacity,
    colour = share of the hours spent at its limit, an arrowhead in the middle
    for the direction of the net flow.  The line style says what the branch is:
    solid for AC at or above ``maps.grid.hv_threshold_kv`` (220 kV), dashed
    below it, dotted on a dark outline for DC links; a diamond marks a
    phase-shifting transformer (``maps.grid.phase_shifters``).  A branch with
    both ends at the same place (a transformer between two voltage levels of
    one substation zone) is drawn as a coloured ring around that point.
    Hovering a midpoint or a ring gives the branch's numbers.
``price_map``
    Time-averaged nodal electricity price of every AC bus.  Buses that share a
    point (the 380 kV and 150 kV buses of one zone) are drawn as concentric
    discs, the lower voltage inside, so a price step across a transformer reads
    as a ring of another colour.
``congestion_ranking``
    The branches most often at their limit, with the hours near it.
``loading_duration``
    Loading-duration curves of the same branches.

Plotly ``geo`` axes, not cartopy: no tile server, the figure pans and zooms in
the page, and the polygons come from the project's own GeoJSON
(:mod:`pypsa2html.geodata`).  The map zooms on ``maps.focus`` (all locations
when empty), whose regions are filled in light colours, the others in a
neutral grey.

Geometry of the branches
    *Parallel corridors* (several branches between the same two points: the
    380 kV and the 150 kV corridor between two zones, an AC line beside a DC
    link) are bent into a symmetric fan of quadratic Bézier curves whose ends
    sit exactly on the bus points; a single corridor stays straight.
    *A branch to a bus outside the focus* (a neighbour country, one bus at its
    centroid) is drawn from the focus bus towards the far bus until it is
    ``maps.grid.neighbour_reach_km`` inside the far bus's region, or up to the
    far bus if that is closer, and labelled with the far bus's name; without a
    region polygon it falls back to a short stub.  The map extent grows to
    show those ends.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import sample_colorscale

from ..extract.grid import DURATION_POINTS, focus_mask, grid_tables, maps_config
from ..nodes import PSEUDO_LOCATIONS
from .base import CHART_HEIGHT, FONT_SIZE, combine_charts

logger = logging.getLogger(__name__)

MAP_HEIGHT = 780

#: Light grey at zero, then warm colours: "never at the limit" stays neutral.
CONGESTION_SCALE = [
    [0.0, "#c8c8c8"],
    [0.02, "#fee08b"],
    [0.25, "#fdae61"],
    [0.5, "#f46d43"],
    [0.75, "#d73027"],
    [1.0, "#67000d"],
]
PRICE_SCALE = "RdYlBu_r"

_REGION_FILL = "#f1f1ed"
_REGION_LINE = "#a3a3a3"
_FOCUS_LINE = "#5c5c5c"
_OVERLAY_LINE = "#8f8f8f"
_BUS_COLOR = "#303030"
_IDLE_LINE = "#9a9a9a"
_DC_OUTLINE = "#262626"
_PST_COLOR = "#1b1b1b"

#: Light fills of the focus regions, in ``maps.focus`` order, when
#: ``maps.grid.focus_colors`` does not name one.
FOCUS_PALETTE = (
    "#cfe2f3",  # blue
    "#fde1c4",  # orange
    "#d6ecd2",  # green
    "#e9dbf0",  # violet
    "#faf0bd",  # yellow
    "#d2ebea",  # teal
    "#f5d5d8",  # rose
    "#e0e0f4",  # lavender
)

#: Line width (px) of the largest branch and of the thinnest one.
_WIDTH_MAX = 11.0
_WIDTH_MIN = 1.2

#: Points of a bent corridor.
BEZIER_POINTS = 15
#: Apex offset between two neighbouring parallel corridors: this share of
#: their length, kept between 1 % and 5 % of the map width.
_BEND = 0.25
_BEND_MIN = 0.01
_BEND_MAX = 0.05
#: Fallback stub (no region polygon for the far bus), share of the map width.
_STUB = 0.09
#: Margin around the focus buses, and around the drawn ends, share of the span.
_PAD = 0.12
_PAD_ENDS = 0.05
#: Where a phase-shifter's diamond sits, from the branch's focus end: this
#: share of the branch, at most this share of the map width.
_PST_AT = 0.22
_PST_MAX = 0.04

#: Line style of each kind of branch.
_DASH = {"hv": "solid", "lv": "dash", "dc": "dot"}

_KM_PER_DEG_LAT = 110.57
_KM_PER_DEG_LON = 111.32


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _tables(ctx) -> dict[int, tuple[pd.DataFrame, pd.DataFrame, dict]]:
    out = {}
    if not hasattr(ctx, "networks") or not hasattr(ctx, "horizons"):
        return out
    for horizon in ctx.horizons:
        result = grid_tables(ctx, horizon)
        if result is None:
            continue
        branches, buses, curves = result
        if branches.empty:
            continue
        out[int(horizon)] = (branches, buses, curves)
    return out


def _focus(ctx) -> list[str]:
    return list(getattr(maps_config(ctx), "focus", []) or [])


def _grid_cfg(ctx):
    return maps_config(ctx).grid


def _real(buses: pd.DataFrame) -> pd.DataFrame:
    return buses.loc[~buses["location"].isin(PSEUDO_LOCATIONS)]


def _extent(buses: pd.DataFrame, focus: list[str]) -> tuple[float, float, float, float]:
    """``(lon0, lon1, lat0, lat1)`` around the focus buses, with a margin."""
    pts = _real(buses)
    if focus:
        inside = pts.loc[pts["location"].isin(focus)]
        if len(inside):
            pts = inside
    pts = pts.dropna(subset=["x", "y"])
    if pts.empty:
        return (-11.0, 30.0, 34.0, 71.0)
    lon0, lon1 = float(pts.x.min()), float(pts.x.max())
    lat0, lat1 = float(pts.y.min()), float(pts.y.max())
    span = max(lon1 - lon0, (lat1 - lat0) / math.cos(math.radians((lat0 + lat1) / 2)), 1.0)
    pad = _PAD * span
    return (lon0 - pad, lon1 + pad, lat0 - pad * 0.7, lat1 + pad * 0.7)


def _grow_extent(extent, paths: list[pd.DataFrame]) -> tuple[float, float, float, float]:
    """``extent`` grown to hold every drawn branch, with a small margin."""
    lon0, lon1, lat0, lat1 = extent
    xs: list[float] = []
    ys: list[float] = []
    for frame in paths:
        if frame is None or frame.empty:
            continue
        for lon, lat in zip(frame["lon"], frame["lat"], strict=True):
            xs.extend(lon)
            ys.extend(lat)
    if not xs:
        return extent
    xa = np.asarray(xs, dtype=float)
    ya = np.asarray(ys, dtype=float)
    ok = np.isfinite(xa) & np.isfinite(ya)
    if not ok.any():
        return extent
    x0, x1 = float(xa[ok].min()), float(xa[ok].max())
    y0, y1 = float(ya[ok].min()), float(ya[ok].max())
    if x0 >= lon0 and x1 <= lon1 and y0 >= lat0 and y1 <= lat1:
        return extent
    pad_x = _PAD_ENDS * (max(lon1, x1) - min(lon0, x0))
    pad_y = _PAD_ENDS * (max(lat1, y1) - min(lat0, y0))
    return (
        min(lon0, x0 - pad_x), max(lon1, x1 + pad_x),
        min(lat0, y0 - pad_y), max(lat1, y1 + pad_y),
    )


def _in_extent(x, y, extent) -> np.ndarray:
    lon0, lon1, lat0, lat1 = extent
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return (x >= lon0) & (x <= lon1) & (y >= lat0) & (y <= lat1)


def _drawable(branches: pd.DataFrame, extent, buses: pd.DataFrame | None = None,
              focus: list[str] | None = None) -> pd.DataFrame:
    """Branches with coordinates, one end inside the extent and, when a focus
    is set, one end in a focus location (neighbour-to-neighbour lines that
    merely cross the frame are left out)."""
    b = branches.dropna(subset=["x0", "y0", "x1", "y1"])
    keep = _in_extent(b.x0, b.y0, extent) | _in_extent(b.x1, b.y1, extent)
    if focus and buses is not None:
        keep &= focus_mask(b, buses, focus).to_numpy()
    return b.loc[keep]


def _point_branch(b: pd.DataFrame) -> pd.Series:
    """Branches whose two ends share a point (transformers inside a zone)."""
    return (np.hypot(b.x1 - b.x0, b.y1 - b.y0) < 1e-6)


def _style(b: pd.DataFrame, grid_cfg) -> pd.Series:
    """``hv`` (solid), ``lv`` (dashed) or ``dc`` (dotted) for every branch."""
    dc_carriers = {str(c).lower() for c in (getattr(grid_cfg, "dc_carriers", None) or ["DC"])}
    threshold = float(getattr(grid_cfg, "hv_threshold_kv", 220.0))
    if "carrier" in b.columns:
        carrier = b["carrier"].astype(str).str.lower()
    else:
        carrier = pd.Series("", index=b.index)
    is_dc = (b["component"] == "Link") & carrier.isin(dc_carriers)
    v = pd.to_numeric(b["v_nom"], errors="coerce")
    style = pd.Series("hv", index=b.index, dtype=object)
    style[(v < threshold).to_numpy()] = "lv"
    style[is_dc.to_numpy()] = "dc"
    return style


# ---------------------------------------------------------------------------
# Branch geometry: neighbour ends, bent parallel corridors
# ---------------------------------------------------------------------------

def _km(lat: float) -> tuple[float, float]:
    """km per degree of longitude and of latitude around ``lat``."""
    return _KM_PER_DEG_LON * max(math.cos(math.radians(lat)), 1e-6), _KM_PER_DEG_LAT


def _far_end(b: pd.DataFrame, buses: pd.DataFrame, focus: list[str], extent) -> pd.Series:
    """Which end of each branch lies outside the area shown: ``0``, ``1`` or ``-1``.

    With a focus, the end whose bus is not in a focus location (the other one
    is: :func:`_drawable` keeps nothing else); without one, an end outside the
    frame (a bus at a pseudo-location).
    """
    out = pd.Series(-1, index=b.index, dtype=int)
    if focus:
        loc = buses["location"]
        in0 = b.bus0.map(loc).isin(focus).to_numpy()
        in1 = b.bus1.map(loc).isin(focus).to_numpy()
    else:
        in0 = _in_extent(b.x0, b.y0, extent)
        in1 = _in_extent(b.x1, b.y1, extent)
    out[in0 & ~in1] = 1
    out[~in0 & in1] = 0
    return out


def _region_shapes(ctx) -> dict[str, object]:
    """``{feature name: polygon}`` of the regions file (EPSG:4326)."""
    from ..geodata import regions_lonlat

    regions = regions_lonlat(ctx)
    if regions is None or regions.empty:
        return {}
    shapes: dict[str, object] = {}
    for name, row in regions.iterrows():
        geom = row.geometry
        if geom is not None and not geom.is_empty:
            shapes[str(name)] = geom
    return shapes


def _shape_of(bus: str, buses: pd.DataFrame, shapes: dict[str, object]):
    """The region polygon of ``bus``: named after it, its location or its stem."""
    if not shapes:
        return None
    candidates = [str(bus)]
    if bus in buses.index:
        candidates.append(str(buses.at[bus, "location"]))
    candidates.append(str(bus).split(" ", 1)[0])
    for key in candidates:
        if key in shapes:
            return shapes[key]
    return None


def _coords(geom) -> np.ndarray:
    try:
        import shapely

        return shapely.get_coordinates(geom)
    except (ImportError, AttributeError):  # pragma: no cover - shapely < 2
        parts = getattr(geom, "geoms", [geom])
        return np.array([c for g in parts for c in getattr(g, "coords", [])])


def _reach_point(ax: float, ay: float, bx: float, by: float, polygon,
                 reach_km: float) -> tuple[float, float] | None:
    """Where the segment A → B is ``reach_km`` inside ``polygon`` (or B itself).

    ``None`` when the segment never enters the polygon.
    """
    try:
        from shapely.geometry import LineString, Point
    except ImportError:  # pragma: no cover - shapely ships with geopandas
        return None
    segment = LineString([(ax, ay), (bx, by)])
    if segment.length == 0 or not segment.intersects(polygon):
        return None
    if polygon.contains(Point(ax, ay)):
        t_in = 0.0
    else:
        coords = _coords(segment.intersection(polygon))
        if not len(coords):
            return None
        t_in = min(segment.project(Point(float(x), float(y)), normalized=True) for x, y in coords)
    kx, ky = _km((ay + by) / 2)
    length_km = math.hypot((bx - ax) * kx, (by - ay) * ky)
    if length_km <= 0:
        return None
    t = min(1.0, t_in + reach_km / length_km)
    return ax + t * (bx - ax), ay + t * (by - ay)


def _stub_point(ax, ay, bx, by, extent) -> tuple[float, float] | None:
    """A short stub from A towards B (``_STUB`` of the map width), or ``None``."""
    lon0, lon1, _, _ = extent
    length = _STUB * max(lon1 - lon0, 1e-6)
    cos = max(math.cos(math.radians(ay)), 1e-6)
    dx, dy = (bx - ax) * cos, by - ay
    dist = math.hypot(dx, dy)
    if dist <= length:
        return None
    return ax + dx / dist * length / cos, ay + dy / dist * length


def _bezier(p0, p2, control, points: int = BEZIER_POINTS) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, points)[:, None]
    a, b, c = np.asarray(p0, float), np.asarray(p2, float), np.asarray(control, float)
    curve = (1 - t) ** 2 * a + 2 * (1 - t) * t * c + t ** 2 * b
    return curve[:, 0], curve[:, 1]


def _bearing(x0, y0, x1, y1) -> np.ndarray:
    """Compass bearing (degrees clockwise from north) from point 0 to point 1."""
    lat_m = np.radians((np.asarray(y0) + np.asarray(y1)) / 2)
    dx = (np.asarray(x1) - np.asarray(x0)) * np.cos(lat_m)
    dy = np.asarray(y1) - np.asarray(y0)
    return (np.degrees(np.arctan2(dx, dy)) + 360.0) % 360.0


def _paths(b: pd.DataFrame, buses: pd.DataFrame, extent, focus: list[str],
           shapes: dict[str, object], reach_km: float) -> pd.DataFrame:
    """Drawn geometry of every (non-point) branch.

    Columns: ``lon``, ``lat`` (the polyline, bus0 end first), ``xm``, ``ym``
    (its middle), ``bearing`` (of the bus0 → bus1 tangent there), ``stub``
    (the far bus of a branch cut short, else ``""``), ``xe``, ``ye`` (the
    drawn end away from ``near``) and ``near`` (``0`` / ``1``: the end in the
    area shown, bus0 when both are).
    """
    columns = ["lon", "lat", "xm", "ym", "bearing", "stub", "xe", "ye", "near"]
    if b.empty:
        return pd.DataFrame(columns=columns)
    ends = b[["x0", "y0", "x1", "y1"]].astype(float).copy()
    far = _far_end(b, buses, focus, extent)
    ends["stub"] = ""
    ends["near"] = np.where(far.to_numpy() == 0, 1, 0)
    for name in b.index[far.to_numpy() >= 0]:
        side = int(far[name])
        near = 1 - side
        far_bus = str(b.at[name, f"bus{side}"])
        ax, ay = ends.at[name, f"x{near}"], ends.at[name, f"y{near}"]
        bx, by = ends.at[name, f"x{side}"], ends.at[name, f"y{side}"]
        point = None
        if focus:
            shape = _shape_of(far_bus, buses, shapes)
            if shape is not None:
                point = _reach_point(ax, ay, bx, by, shape, reach_km)
        if point is None:
            point = _stub_point(ax, ay, bx, by, extent)
            if point is None:
                continue
        ends.at[name, f"x{side}"] = point[0]
        ends.at[name, f"y{side}"] = point[1]
        ends.at[name, "stub"] = far_bus

    lon0, lon1, lat0, _ = extent
    width_km = (lon1 - lon0) * _km(lat0)[0]
    ends["_key"] = [
        tuple(sorted(((round(r.x0, 4), round(r.y0, 4)), (round(r.x1, 4), round(r.y1, 4)))))
        for r in ends.itertuples()
    ]
    offset = pd.Series(0.0, index=b.index)
    order = b.sort_values(["v_nom", "capacity"], ascending=[False, False]).index
    for _, group in ends.loc[order].groupby("_key", sort=False):
        k = len(group)
        if k < 2:
            continue
        (ax, ay), (bx, by) = group["_key"].iloc[0]
        kx, ky = _km((ay + by) / 2)
        length = math.hypot((bx - ax) * kx, (by - ay) * ky)
        step = min(max(_BEND * length, _BEND_MIN * width_km), _BEND_MAX * width_km)
        for i, name in enumerate(group.index):
            offset[name] = (i - (k - 1) / 2) * step

    rows = []
    for name, r in ends.iterrows():
        x0, y0, x1, y1 = float(r["x0"]), float(r["y0"]), float(r["x1"]), float(r["y1"])
        off = float(offset[name])
        if off != 0.0:
            (ax, ay), (bx, by) = r["_key"]
            kx, ky = _km((ay + by) / 2)
            dx, dy = (bx - ax) * kx, (by - ay) * ky
            length = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / length, dx / length  # unit normal of the canonical A -> B, km
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            # The apex of a quadratic Bézier lies halfway to its control point.
            cx, cy = mx + 2 * off * nx / kx, my + 2 * off * ny / ky
            lon, lat = _bezier((x0, y0), (x1, y1), (cx, cy))
            xm, ym = 0.25 * x0 + 0.5 * cx + 0.25 * x1, 0.25 * y0 + 0.5 * cy + 0.25 * y1
        else:
            lon, lat = np.array([x0, x1]), np.array([y0, y1])
            xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
        # The tangent of a quadratic Bézier at t = 1/2 is parallel to its chord.
        bearing = float(_bearing(x0, y0, x1, y1))
        near = int(r["near"])
        rows.append({
            "lon": [float(v) for v in lon], "lat": [float(v) for v in lat],
            "xm": float(xm), "ym": float(ym), "bearing": bearing, "stub": str(r["stub"]),
            "xe": x0 if near == 1 else x1, "ye": y0 if near == 1 else y1, "near": near,
        })
    return pd.DataFrame(rows, index=b.index, columns=columns)


def _polyline_km(lon, lat) -> np.ndarray:
    """Cumulative length (km) along a polyline, from its first point."""
    x, y = np.asarray(lon, float), np.asarray(lat, float)
    if len(x) < 2:
        return np.zeros(len(x))
    seg = np.hypot(np.diff(x) * _KM_PER_DEG_LON * np.cos(np.radians(y[:-1])),
                   np.diff(y) * _KM_PER_DEG_LAT)
    return np.concatenate([[0.0], np.cumsum(seg)])


def _along(lon, lat, t: float) -> tuple[float, float]:
    """The point at fraction ``t`` of a polyline's length."""
    x, y = np.asarray(lon, float), np.asarray(lat, float)
    cum = _polyline_km(x, y)
    if len(x) < 2 or cum[-1] <= 0:
        return float(x[0]), float(y[0])
    target = t * cum[-1]
    return float(np.interp(target, cum, x)), float(np.interp(target, cum, y))


def _stub_labels(paths: pd.DataFrame) -> go.Scattergeo | None:
    """One label per far bus, at the mean of the drawn ends towards it."""
    rows = paths.loc[paths.stub != ""]
    if rows.empty:
        return None
    lon, lat, text = [], [], []
    for neighbour, group in rows.groupby("stub"):
        lon.append(float(group.xe.mean()))
        lat.append(float(group.ye.mean()))
        text.append(f"→ {neighbour}")
    return go.Scattergeo(
        lon=lon, lat=lat, mode="text", text=text, textposition="top center",
        textfont={"size": FONT_SIZE - 3, "color": "#444444"}, hoverinfo="skip",
        showlegend=False, name="neighbours",
    )


def _widths(capacity: pd.Series, reference: float) -> pd.Series:
    ref = max(float(reference), 1.0)
    return _WIDTH_MIN + (_WIDTH_MAX - _WIDTH_MIN) * np.sqrt(capacity.clip(lower=0) / ref)


def _label(row) -> str:
    if row.component == "Transformer":
        return f"{row.bus0} / {row.bus1} transformer"
    return f"{row.bus0} – {row.bus1}"


def _fmt_mw(value: float) -> str:
    return f"{value:,.0f} MW".replace(",", " ")


def _hover(b: pd.DataFrame, phase_shifters: set[str] | None = None) -> list[str]:
    phase_shifters = phase_shifters or set()
    texts = []
    for name, r in b.iterrows():
        cap = _fmt_mw(r.capacity)
        if r.capacity_rev > 0 and abs(r.capacity_rev - r.capacity) > 1:
            cap += f" (back: {_fmt_mw(r.capacity_rev)})"
        net = r.energy_fwd - r.energy_rev
        direction = f"{r.bus0} → {r.bus1}" if net >= 0 else f"{r.bus1} → {r.bus0}"
        kind = f"{r.kind}" + (f", {r.v_nom:.0f} kV" if np.isfinite(r.v_nom) else "")
        if str(name) in phase_shifters:
            kind += ", phase-shifting transformer"
        lines = [
            f"<b>{_label(r)}</b>",
            f"{kind} · {name}",
            f"usable capacity {cap}" + (f", of which built {_fmt_mw(r.built)}" if r.built >= 1 else ""),
            f"at the limit {r.hours_limit:,.0f} h ({r.share_limit:.1%}), near it {r.hours_near:,.0f} h".replace(",", " "),
            f"mean loading {r.mean_loading:.0%}",
            f"flow {r.energy_fwd:.2f} TWh →, {r.energy_rev:.2f} TWh ←; net {abs(net):.2f} TWh {direction}",
        ]
        if np.isfinite(r.rent):
            lines.append(f"congestion rent {r.rent:,.1f} MEUR/a, mean |Δprice| {r.mean_spread:.1f} EUR/MWh".replace(",", " "))
        texts.append("<br>".join(lines))
    return texts


# ---------------------------------------------------------------------------
# Polygons and layout
# ---------------------------------------------------------------------------

def focus_colors(focus: list[str], configured: dict[str, str] | None = None) -> dict[str, str]:
    """Fill colour of each focus location: configured, else the light palette."""
    configured = dict(configured or {})
    out, i = {}, 0
    for loc in focus:
        if loc in configured:
            out[loc] = configured[loc]
        else:
            out[loc] = FOCUS_PALETTE[i % len(FOCUS_PALETTE)]
            i += 1
    return out


def _feature_location(name: str, buses: pd.DataFrame | None, locations: set[str]) -> str:
    """The location a region feature belongs to (itself, or its bus's)."""
    if name in locations or buses is None:
        return name
    for key in (name, name.split(" ", 1)[0]):
        if key in buses.index:
            return str(buses.at[key, "location"])
    return name


def _polygon_traces(ctx, extent, bus_names, buses: pd.DataFrame | None = None,
                    focus: list[str] | None = None) -> list[go.Choropleth]:
    """Regions under everything: focus regions in light colours, others neutral.

    Features of the regions file that belong to one location (zones named
    after their buses) are merged into it, so a split region reads as one
    region.  ``maps.overlays`` are drawn above only with
    ``maps.grid.draw_overlays``.
    """
    from ..geodata import focus_shapes, overlay_layers, regions_lonlat

    try:
        from shapely.geometry import box, mapping
        from shapely.ops import unary_union
    except ImportError:  # pragma: no cover - shapely ships with geopandas
        return []
    focus = list(focus or [])
    grid_cfg = _grid_cfg(ctx)
    lon0, lon1, lat0, lat1 = extent
    frame = box(lon0 - 2, lat0 - 2, lon1 + 2, lat1 + 2)
    tolerance = 0.0015 * max(lon1 - lon0, 0.5)

    def clip(geom):
        if geom is None or geom.is_empty or not geom.intersects(frame):
            return None
        geom = geom.intersection(frame).simplify(tolerance, preserve_topology=True)
        return None if geom.is_empty else geom

    def choropleth(items, fill, line, width, name):
        features = [{"type": "Feature", "id": key, "properties": {}, "geometry": mapping(geom)}
                    for key, geom, _ in items]
        return go.Choropleth(
            geojson={"type": "FeatureCollection", "features": features},
            locations=[key for key, _, _ in items], z=[0] * len(items),
            colorscale=[[0, fill], [1, fill]], showscale=False,
            marker={"line": {"color": line, "width": width}},
            text=[label for _, _, label in items], hovertemplate="%{text}<extra></extra>",
            name=name, showlegend=False,
        )

    traces: list[go.Choropleth] = []
    regions = regions_lonlat(ctx)
    if regions is not None and not regions.empty:
        locations = set(buses["location"].astype(str)) if buses is not None else set()
        merged: dict[str, list] = {}
        labels: dict[str, str] = {}
        for name, row in regions.iterrows():
            loc = _feature_location(str(name), buses, locations)
            merged.setdefault(loc, []).append(row.geometry)
            if str(name) == loc or loc not in labels:
                labels[loc] = str(row.get("label", name)) if str(name) == loc else loc
        colors = focus_colors(focus, getattr(grid_cfg, "focus_colors", None))
        # Exact outlines for the focus regions (maps.grid.focus_shapes) replace
        # the regions file's polygons, which may be Voronoi cells.
        for loc, geom in focus_shapes(ctx).items():
            if loc in colors:
                merged[loc] = [geom]
                labels.setdefault(loc, loc)
        neutral = []
        for loc, geoms in merged.items():
            geoms = [g for g in geoms if g is not None and not g.is_empty]
            if not geoms:
                continue
            geom = clip(geoms[0] if len(geoms) == 1 else unary_union(geoms))
            if geom is None:
                continue
            if loc in colors:
                traces.append(choropleth([(loc, geom, labels[loc])], colors[loc], _FOCUS_LINE,
                                         1.6, f"region {loc}"))
            else:
                neutral.append((loc, geom, labels[loc]))
        if neutral:
            traces.insert(0, choropleth(neutral, _REGION_FILL, _REGION_LINE, 1.0, "regions"))
    if getattr(grid_cfg, "draw_overlays", False):
        for layer in overlay_layers(ctx, bus_names):
            items = []
            for name, row in layer.iterrows():
                geom = clip(row.geometry)
                if geom is not None:
                    items.append((str(name), geom, str(row.get("label", name))))
            if items:
                traces.append(choropleth(items, "rgba(0,0,0,0)", _OVERLAY_LINE, 0.6, "zones"))
    return traces


def _geo_layout(fig: go.Figure, extent, title: str) -> None:
    lon0, lon1, lat0, lat1 = extent
    fig.update_geos(
        projection_type="mercator",
        lonaxis_range=[lon0, lon1],
        lataxis_range=[lat0, lat1],
        resolution=50,
        showland=True, landcolor="#fbfbf9",
        showocean=True, oceancolor="#e9f1f7",
        showlakes=False,
        showcountries=True, countrycolor="#7a7a7a", countrywidth=1.0,
        showcoastlines=True, coastlinecolor="#7a7a7a", coastlinewidth=0.8,
        showframe=False,
    )
    fig.update_layout(
        height=MAP_HEIGHT,
        margin={"l": 10, "r": 10, "t": 70, "b": 10},
        font={"size": FONT_SIZE - 2},
        title={"text": title, "x": 0.01, "xanchor": "left", "y": 0.985, "yanchor": "top"},
        legend={"x": 0.01, "y": 0.02, "xanchor": "left", "yanchor": "bottom",
                "bgcolor": "rgba(255,255,255,0.8)"},
        hoverlabel={"align": "left"},
    )


def _horizon_menu(fig: go.Figure, groups: list[tuple[int, list[int]]], n_background: int) -> None:
    """Dropdown switching the per-horizon traces; background traces stay on."""
    total = len(fig.data)
    if len(groups) < 2:
        return
    buttons = []
    for horizon, idx in groups:
        visible = [True] * n_background + [False] * (total - n_background)
        for i in idx:
            visible[i] = True
        buttons.append({"label": str(horizon), "method": "update", "args": [{"visible": visible}]})
    first = groups[0][1]
    for i in range(n_background, total):
        fig.data[i].visible = i in first
    fig.update_layout(updatemenus=[{
        "active": 0, "buttons": buttons, "direction": "down", "showactive": True,
        "x": 0.99, "xanchor": "right", "y": 0.995, "yanchor": "top", "name": "Horizon",
    }])


def _legend_widths(fig: go.Figure, reference: float) -> int:
    """Dummy traces naming the line widths; returns how many were added."""
    sizes = [s for s in (500, 2000, 5000, 10000) if s <= 1.5 * reference] or [round(reference)]
    for s in sizes[-3:]:
        fig.add_trace(go.Scattergeo(
            lon=[None, None], lat=[None, None], mode="lines",
            line={"width": float(_widths(pd.Series([s]), reference).iloc[0]), "color": _IDLE_LINE},
            name=f"{s / 1000:g} GW usable", hoverinfo="skip", showlegend=True,
        ))
    return len(sizes[-3:])


def style_labels(grid_cfg) -> dict[str, str]:
    """Legend label of each line style."""
    kv = f"{float(getattr(grid_cfg, 'hv_threshold_kv', 220.0)):g} kV"
    return {"hv": f"AC ≥ {kv}", "lv": f"AC < {kv}", "dc": "DC link"}


def _legend_styles(fig: go.Figure, styles: set[str], grid_cfg) -> None:
    """Dummy traces naming the line styles present on the map."""
    labels = style_labels(grid_cfg)
    for style in ("hv", "lv", "dc"):
        if style not in styles:
            continue
        fig.add_trace(go.Scattergeo(
            lon=[None, None], lat=[None, None], mode="lines",
            line={"width": 3.0, "color": _DC_OUTLINE if style == "dc" else "#6b6b6b",
                  "dash": _DASH[style]},
            name=labels[style], hoverinfo="skip", showlegend=True, legendgroup=f"style-{style}",
        ))


def _branch_traces(fig: go.Figure, name, path, style: str, width: float, color: str) -> None:
    """One branch; a DC link gets a dark outline under its dotted line."""
    if style == "dc":
        fig.add_trace(go.Scattergeo(
            lon=path["lon"], lat=path["lat"], mode="lines",
            line={"width": float(width) + 2.5, "color": _DC_OUTLINE}, hoverinfo="skip",
            showlegend=False, name=f"{name} (outline)",
        ))
    fig.add_trace(go.Scattergeo(
        lon=path["lon"], lat=path["lat"], mode="lines",
        line={"width": float(width), "color": color, "dash": _DASH[style]}, hoverinfo="skip",
        showlegend=False, name=str(name),
    ))


def _phase_shifter_trace(lines: pd.DataFrame, paths: pd.DataFrame, rings: pd.DataFrame,
                         names: set[str], extent) -> go.Scattergeo | None:
    """Diamonds on the phase-shifting transformers, near their focus end."""
    if not names:
        return None
    lon0, lon1, lat0, lat1 = extent
    cap_km = _PST_MAX * (lon1 - lon0) * _km((lat0 + lat1) / 2)[0]
    lon, lat, text = [], [], []
    for name in lines.index.intersection(list(names)):
        path = paths.loc[name]
        length = float(_polyline_km(path["lon"], path["lat"])[-1])
        share = min(_PST_AT, cap_km / length) if length > 0 else 0.0
        t = share if int(path["near"]) == 0 else 1 - share
        x, y = _along(path["lon"], path["lat"], t)
        lon.append(x)
        lat.append(y)
        text.append(f"<b>{_label(lines.loc[name])}</b><br>phase-shifting transformer · {name}")
    for name in rings.index.intersection(list(names)):
        r = rings.loc[name]
        lon.append(float(r.x0))
        lat.append(float(r.y0))
        text.append(f"<b>{_label(r)}</b><br>phase-shifting transformer · {name}")
    if not lon:
        return None
    return go.Scattergeo(
        lon=lon, lat=lat, mode="markers",
        marker={"symbol": "diamond", "size": 13, "color": _PST_COLOR,
                "line": {"width": 1.5, "color": "#ffffff"}},
        text=text, hovertemplate="%{text}<extra></extra>",
        name="phase-shifting transformer", showlegend=True, legendgroup="pst",
    )


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def _geometry(ctx, tables, focus, base_extent):
    """Drawn branches of every horizon, the extent that shows them all, the buses.

    Returns ``({horizon: (drawable, lines, rings, paths)}, extent, buses)``.
    """
    grid_cfg = _grid_cfg(ctx)
    reach = float(getattr(grid_cfg, "neighbour_reach_km", 40.0))
    all_buses = pd.concat([t[1] for t in tables.values()])
    all_buses = all_buses.loc[~all_buses.index.duplicated()]
    shapes = _region_shapes(ctx) if focus else {}
    out = {}
    for horizon, (branches, buses, _) in tables.items():
        b = _drawable(branches, base_extent, buses, focus)
        point = _point_branch(b)
        lines = b.loc[~point].sort_values("capacity", ascending=False)
        paths = _paths(lines, buses, base_extent, focus, shapes, reach)
        out[horizon] = (b, lines, b.loc[point], paths)
    extent = _grow_extent(base_extent, [v[3] for v in out.values()])
    return out, extent, all_buses


def congestion_map(ctx, node: str, section) -> go.Figure | None:
    """Transmission branches coloured by the share of hours at their limit."""
    tables = _tables(ctx)
    if not tables:
        logger.warning("section %s: no transmission branches", section.id)
        return None
    grid_cfg = _grid_cfg(ctx)
    focus = _focus(ctx)
    first_buses = next(iter(tables.values()))[1]
    base_extent = _extent(first_buses, focus)
    cmax = max(float(grid_cfg.congestion_scale_max), 1e-3)
    phase_shifters = set(getattr(grid_cfg, "phase_shifters", None) or [])
    geometry, extent, all_buses = _geometry(ctx, tables, focus, base_extent)

    ref = 1.0
    styles: set[str] = set()
    for b, lines, _, _ in geometry.values():
        if len(b):
            ref = max(ref, float(b.capacity.max()))
        if len(lines):
            styles |= set(_style(lines, grid_cfg))

    fig = go.Figure()
    for trace in _polygon_traces(ctx, extent, set(all_buses.index), all_buses, focus):
        fig.add_trace(trace)
    _legend_widths(fig, ref)
    _legend_styles(fig, styles, grid_cfg)
    n_background = len(fig.data)

    groups: list[tuple[int, list[int]]] = []
    for horizon, (b, lines, rings, paths) in geometry.items():
        start = len(fig.data)
        buses = tables[horizon][1]
        if len(lines):
            share = (lines.share_limit / cmax).clip(0, 1)
            colors = sample_colorscale(CONGESTION_SCALE, share.tolist())
            widths = _widths(lines.capacity, ref)
            style = _style(lines, grid_cfg)
            for name, color, width in zip(lines.index, colors, widths, strict=True):
                _branch_traces(fig, name, paths.loc[name], style[name], width, color)
            net = lines.energy_fwd - lines.energy_rev
            bearing = paths.bearing.to_numpy(float)
            bearing = np.where((net >= 0).to_numpy(), bearing, (bearing + 180.0) % 360.0)
            fig.add_trace(go.Scattergeo(
                lon=paths.xm, lat=paths.ym, mode="markers",
                marker={
                    "symbol": "triangle-up", "angle": bearing.tolist(), "angleref": "north",
                    "size": (8 + 0.9 * widths).tolist(),
                    "color": (lines.share_limit * 100).tolist(),
                    "cmin": 0, "cmax": cmax * 100, "colorscale": CONGESTION_SCALE,
                    "line": {"width": 0.8, "color": "#3a3a3a"},
                    "colorbar": {"title": {"text": "Hours at the limit<br>(% of the year)", "side": "top"},
                                 "ticksuffix": "%", "len": 0.55, "x": 1.0, "y": 0.45},
                },
                text=_hover(lines, phase_shifters), hovertemplate="%{text}<extra></extra>",
                name="branch (arrow = net flow)", showlegend=False,
            ))
            labels = _stub_labels(paths)
            if labels is not None:
                fig.add_trace(labels)
        if len(rings):
            fig.add_trace(go.Scattergeo(
                lon=rings.x0, lat=rings.y0, mode="markers",
                marker={
                    "symbol": "circle-open", "size": 17,
                    "color": (rings.share_limit * 100).tolist(),
                    "cmin": 0, "cmax": cmax * 100, "colorscale": CONGESTION_SCALE,
                    "line": {"width": 3.5},
                },
                text=_hover(rings, phase_shifters), hovertemplate="%{text}<extra></extra>",
                name="transformer (ring)", showlegend=True,
            ))
        pst = _phase_shifter_trace(lines, paths, rings, phase_shifters, extent)
        if pst is not None:
            fig.add_trace(pst)
        ends = pd.Index(b.bus0).union(pd.Index(b.bus1))
        nodes = buses.loc[buses.index.intersection(ends)].dropna(subset=["x", "y"])
        if len(nodes):
            fig.add_trace(go.Scattergeo(
                lon=nodes.x, lat=nodes.y, mode="markers",
                marker={"size": 5, "color": _BUS_COLOR},
                text=[f"<b>{i}</b><br>{r.v_nom:.0f} kV, {r.location}" for i, r in nodes.iterrows()],
                hovertemplate="%{text}<extra></extra>", name="bus", showlegend=False,
            ))
        groups.append((horizon, list(range(start, len(fig.data)))))

    _geo_layout(fig, extent, section.title)
    _horizon_menu(fig, groups, n_background)
    return fig


def price_map(ctx, node: str, section) -> go.Figure | None:
    """Time-averaged nodal electricity prices, concentric by voltage level."""
    tables = _tables(ctx)
    if not tables:
        return None
    grid_cfg = _grid_cfg(ctx)
    focus = _focus(ctx)
    first_buses = next(iter(tables.values()))[1]
    base_extent = _extent(first_buses, focus)
    geometry, extent, all_buses = _geometry(ctx, tables, focus, base_extent)
    ref = 1.0
    for b, _, _, _ in geometry.values():
        if len(b):
            ref = max(ref, float(b.capacity.max()))

    fig = go.Figure()
    for trace in _polygon_traces(ctx, extent, set(all_buses.index), all_buses, focus):
        fig.add_trace(trace)
    n_background = len(fig.data)

    groups: list[tuple[int, list[int]]] = []
    for horizon, (b, lines, _, paths) in geometry.items():
        start = len(fig.data)
        buses = tables[horizon][1]
        if len(lines):
            style = _style(lines, grid_cfg)
            for name, width in zip(lines.index, 0.6 * _widths(lines.capacity, ref), strict=True):
                path = paths.loc[name]
                fig.add_trace(go.Scattergeo(
                    lon=path["lon"], lat=path["lat"], mode="lines",
                    line={"width": float(width),
                          "color": "#8c8c8c" if style[name] == "dc" else "#bdbdbd",
                          "dash": _DASH[style[name]]},
                    hoverinfo="skip", showlegend=False, name=str(name),
                ))
            labels = _stub_labels(paths)
            if labels is not None:
                fig.add_trace(labels)
        ends = pd.Index(b.bus0).union(pd.Index(b.bus1))
        nodes = buses.loc[buses.index.intersection(ends)].dropna(subset=["x", "y", "price_mean"])
        nodes = nodes.loc[_in_extent(nodes.x, nodes.y, extent)]
        if nodes.empty:
            groups.append((horizon, list(range(start, len(fig.data)))))
            continue
        levels = sorted(nodes.v_nom.fillna(0).unique(), reverse=True)
        size_of = {v: 30 - 10 * i for i, v in enumerate(levels)}
        nodes = nodes.assign(_size=nodes.v_nom.fillna(0).map(size_of).clip(lower=8))
        nodes = nodes.sort_values("_size", ascending=False)
        lo, hi = float(nodes.price_mean.min()), float(nodes.price_mean.max())
        if hi - lo < 1.0:
            lo, hi = lo - 1.0, hi + 1.0
        text = [
            f"<b>{i}</b><br>{r.v_nom:.0f} kV, {r.location}<br>mean price {r.price_mean:.1f} EUR/MWh"
            f"<br>5 / 50 / 95 % of hours: {r.price_p05:.0f} / {r.price_p50:.0f} / {r.price_p95:.0f}"
            for i, r in nodes.iterrows()
        ]
        fig.add_trace(go.Scattergeo(
            lon=nodes.x, lat=nodes.y, mode="markers",
            marker={
                "size": nodes._size.tolist(), "color": nodes.price_mean.round(1).tolist(),
                "cmin": lo, "cmax": hi, "colorscale": PRICE_SCALE,
                "line": {"width": 1.0, "color": "#ffffff"},
                "colorbar": {"title": {"text": "Mean price<br>(EUR/MWh)", "side": "top"}, "len": 0.55, "x": 1.0, "y": 0.45},
            },
            text=text, hovertemplate="%{text}<extra></extra>", name="AC bus", showlegend=False,
        ))
        groups.append((horizon, list(range(start, len(fig.data)))))

    _geo_layout(fig, extent, section.title)
    _horizon_menu(fig, groups, n_background)
    return fig


def _ranked(ctx, branches: pd.DataFrame, buses: pd.DataFrame) -> pd.DataFrame:
    focus = _focus(ctx)
    b = branches.loc[focus_mask(branches, buses, focus)]
    b = b.loc[(b.hours_near > 0) | (b.hours_limit > 0)]
    top = int(maps_config(ctx).grid.top)
    return b.sort_values(["hours_limit", "hours_near"], ascending=False).head(top)


def congestion_ranking(ctx, node: str, section) -> go.Figure | None:
    """Branches most often at their limit, per horizon."""
    tables = _tables(ctx)
    grid_cfg = maps_config(ctx).grid
    figures = []
    for horizon, (branches, buses, _) in tables.items():
        top = _ranked(ctx, branches, buses)
        if top.empty:
            continue
        top = top.iloc[::-1]
        labels = [_label(r) for r in top.itertuples()]
        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=labels, x=top.hours_near, orientation="h", name=f"≥ {grid_cfg.near:.0%} of usable capacity",
            marker={"color": "#fdae61"}, hovertext=_hover(top), hovertemplate="%{hovertext}<extra></extra>",
        ))
        fig.add_trace(go.Bar(
            y=labels, x=top.hours_limit, orientation="h", name=f"at the limit (≥ {grid_cfg.limit:.0%})",
            marker={"color": "#b2182b"}, hovertext=_hover(top), hovertemplate="%{hovertext}<extra></extra>",
        ))
        fig.update_layout(
            barmode="overlay", height=max(CHART_HEIGHT, 140 + 34 * len(top)),
            xaxis={"title": "hours per year"}, yaxis={"automargin": True},
            font={"size": FONT_SIZE - 2}, legend={"orientation": "h", "y": -0.12},
            margin={"l": 10, "r": 30, "t": 60, "b": 60},
        )
        figures.append((str(horizon), fig))
    return combine_charts(figures, title=section.title, menu_title="Horizon")


def loading_duration(ctx, node: str, section) -> go.Figure | None:
    """Loading-duration curves of the most congested branches."""
    tables = _tables(ctx)
    grid_cfg = maps_config(ctx).grid
    x = np.linspace(0, 100, DURATION_POINTS)
    figures = []
    for horizon, (branches, buses, curves) in tables.items():
        top = _ranked(ctx, branches, buses).head(min(int(grid_cfg.top), 10))
        if top.empty:
            continue
        fig = go.Figure()
        for name, r in top.iterrows():
            curve = curves.get(str(name))
            if curve is None:
                continue
            fig.add_trace(go.Scatter(
                x=x, y=np.round(curve * 100, 1), mode="lines", name=_label(r),
                hovertemplate="%{y:.0f} % of usable capacity, %{x:.0f} % of hours<extra>" + _label(r) + "</extra>",
            ))
        fig.add_hline(y=grid_cfg.limit * 100, line={"dash": "dot", "color": "#b2182b", "width": 1})
        fig.update_layout(
            height=CHART_HEIGHT, font={"size": FONT_SIZE - 2},
            xaxis={"title": "share of the hours (%)", "range": [0, 100]},
            yaxis={"title": "loading (% of usable capacity)", "rangemode": "tozero"},
            legend={"font": {"size": FONT_SIZE - 4}},
            margin={"l": 60, "r": 30, "t": 60, "b": 50},
        )
        figures.append((str(horizon), fig))
    return combine_charts(figures, title=section.title, menu_title="Horizon")
