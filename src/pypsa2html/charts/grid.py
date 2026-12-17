"""Interactive electricity-grid sections of the maps page (D26).

Four sections, all fed by :func:`pypsa2html.extract.grid.grid_tables`:

``congestion_map``
    Every transmission branch on a zoomable map: width = usable capacity,
    colour = share of the hours spent at its limit, an arrowhead in the middle
    for the direction of the net flow.  A branch with both ends at the same
    place (a transformer between two voltage levels of one substation zone) is
    drawn as a coloured ring around that point.  Hovering a midpoint or a ring
    gives the branch's numbers.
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
when empty); branches leaving it are cut at the frame, which still shows where
they go.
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

_REGION_FILL = "#f3f3ef"
_REGION_LINE = "#b9b9b9"
_OVERLAY_LINE = "#8f8f8f"
_BUS_COLOR = "#303030"
_IDLE_LINE = "#9a9a9a"

#: Line width (px) of the largest branch and of the thinnest one.
_WIDTH_MAX = 11.0
_WIDTH_MIN = 1.2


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
    pad = 0.12 * span
    return (lon0 - pad, lon1 + pad, lat0 - pad * 0.7, lat1 + pad * 0.7)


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


def _segments(b: pd.DataFrame, extent) -> pd.DataFrame:
    """Start, middle and end of each branch, parallel corridors fanned out.

    Corridors joining the same two points (the 380 kV and the 150 kV corridor
    between two zones, an AC line beside a DC link) would be drawn on top of
    each other; they are shifted sideways by a fraction of the map width.
    """
    lon0, lon1, lat0, lat1 = extent
    spacing = 0.011 * max(lon1 - lon0, 1e-6)
    out = b[["x0", "y0", "x1", "y1"]].astype(float).copy()
    key = [
        tuple(sorted(((round(r.x0, 4), round(r.y0, 4)), (round(r.x1, 4), round(r.y1, 4)))))
        for r in out.itertuples()
    ]
    out["_key"] = key
    order = b.sort_values(["v_nom", "capacity"], ascending=[False, False]).index
    for _, group in out.loc[order].groupby("_key", sort=False):
        k = len(group)
        if k < 2:
            continue
        (ax, ay), (bx, by) = group["_key"].iloc[0]
        lat_m = math.radians((ay + by) / 2)
        dx = (bx - ax) * math.cos(lat_m)
        dy = by - ay
        length = math.hypot(dx, dy) or 1.0
        px, py = -dy / length, dx / length
        for i, name in enumerate(group.index):
            off = (i - (k - 1) / 2) * spacing
            out.loc[name, ["x0", "x1"]] += px * off / max(math.cos(lat_m), 1e-6)
            out.loc[name, ["y0", "y1"]] += py * off
    out = _stubs(out, b, extent)
    out["xm"] = (out.x0 + out.x1) / 2
    out["ym"] = (out.y0 + out.y1) / 2
    return out.drop(columns="_key")


def _stubs(out: pd.DataFrame, b: pd.DataFrame, extent) -> pd.DataFrame:
    """Shorten branches to an end outside the frame into a stub towards it.

    A neighbour is often one bus at its country's centroid, hundreds of
    kilometres away; drawn in full, its lines would cross the whole map. The
    stub keeps the direction and is labelled with the neighbour's bus
    (``stub`` column, empty for a branch drawn in full).
    """
    lon0, lon1, lat0, lat1 = extent
    length = 0.09 * max(lon1 - lon0, 1e-6)
    out["stub"] = ""
    in0 = _in_extent(out.x0, out.y0, extent)
    in1 = _in_extent(out.x1, out.y1, extent)
    for i, name in enumerate(out.index):
        if in0[i] == in1[i]:
            continue
        ax, ay, bx, by = (out.at[name, "x0"], out.at[name, "y0"], out.at[name, "x1"], out.at[name, "y1"])
        if not in0[i]:
            ax, ay, bx, by = bx, by, ax, ay
        cos = max(math.cos(math.radians(ay)), 1e-6)
        dx, dy = (bx - ax) * cos, by - ay
        dist = math.hypot(dx, dy)
        if dist <= length:
            continue
        ex, ey = ax + dx / dist * length / cos, ay + dy / dist * length
        if in0[i]:
            out.at[name, "x1"], out.at[name, "y1"] = ex, ey
            out.at[name, "stub"] = str(b.at[name, "bus1"])
        else:
            out.at[name, "x0"], out.at[name, "y0"] = ex, ey
            out.at[name, "stub"] = str(b.at[name, "bus0"])
    return out


def _stub_labels(seg: pd.DataFrame, b: pd.DataFrame) -> go.Scattergeo | None:
    """One label per neighbour, at the outer end of its stubs."""
    rows = seg.loc[seg.stub != ""]
    if rows.empty:
        return None
    lon, lat, text = [], [], []
    for neighbour, group in rows.groupby("stub"):
        outer_x = [r.x1 if b.at[i, "bus1"] == neighbour else r.x0 for i, r in group.iterrows()]
        outer_y = [r.y1 if b.at[i, "bus1"] == neighbour else r.y0 for i, r in group.iterrows()]
        lon.append(float(np.mean(outer_x)))
        lat.append(float(np.mean(outer_y)))
        text.append(f"→ {neighbour}")
    return go.Scattergeo(
        lon=lon, lat=lat, mode="text", text=text, textposition="middle center",
        textfont={"size": FONT_SIZE - 3, "color": "#555555"}, hoverinfo="skip",
        showlegend=False, name="neighbours",
    )


def _bearing(x0, y0, x1, y1) -> np.ndarray:
    """Compass bearing (degrees clockwise from north) from point 0 to point 1."""
    lat_m = np.radians((np.asarray(y0) + np.asarray(y1)) / 2)
    dx = (np.asarray(x1) - np.asarray(x0)) * np.cos(lat_m)
    dy = np.asarray(y1) - np.asarray(y0)
    return (np.degrees(np.arctan2(dx, dy)) + 360.0) % 360.0


def _widths(capacity: pd.Series, reference: float) -> pd.Series:
    ref = max(float(reference), 1.0)
    return _WIDTH_MIN + (_WIDTH_MAX - _WIDTH_MIN) * np.sqrt(capacity.clip(lower=0) / ref)


def _label(row) -> str:
    if row.component == "Transformer":
        return f"{row.bus0} / {row.bus1} transformer"
    return f"{row.bus0} – {row.bus1}"


def _fmt_mw(value: float) -> str:
    return f"{value:,.0f} MW".replace(",", " ")


def _hover(b: pd.DataFrame) -> list[str]:
    texts = []
    for name, r in b.iterrows():
        cap = _fmt_mw(r.capacity)
        if r.capacity_rev > 0 and abs(r.capacity_rev - r.capacity) > 1:
            cap += f" (back: {_fmt_mw(r.capacity_rev)})"
        net = r.energy_fwd - r.energy_rev
        direction = f"{r.bus0} → {r.bus1}" if net >= 0 else f"{r.bus1} → {r.bus0}"
        lines = [
            f"<b>{_label(r)}</b>",
            f"{r.kind}" + (f", {r.v_nom:.0f} kV" if np.isfinite(r.v_nom) else "") + f" · {name}",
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

def _polygon_traces(ctx, extent, bus_names) -> list[go.Choropleth]:
    """Neutral regions under everything, overlay outlines (zones) above them."""
    from ..geodata import overlay_layers, regions_lonlat

    try:
        from shapely.geometry import box, mapping
    except ImportError:  # pragma: no cover - shapely ships with geopandas
        return []
    lon0, lon1, lat0, lat1 = extent
    frame = box(lon0 - 2, lat0 - 2, lon1 + 2, lat1 + 2)
    tolerance = 0.0015 * max(lon1 - lon0, 0.5)

    def feature_collection(gdf):
        feats, names, labels = [], [], []
        for name, row in gdf.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty or not geom.intersects(frame):
                continue
            geom = geom.intersection(frame).simplify(tolerance, preserve_topology=True)
            if geom.is_empty:
                continue
            feats.append({"type": "Feature", "id": str(name), "properties": {},
                          "geometry": mapping(geom)})
            names.append(str(name))
            labels.append(str(row.get("label", name)))
        return {"type": "FeatureCollection", "features": feats}, names, labels

    traces: list[go.Choropleth] = []
    regions = regions_lonlat(ctx)
    if regions is not None:
        fc, names, labels = feature_collection(regions)
        if names:
            traces.append(go.Choropleth(
                geojson=fc, locations=names, z=[0] * len(names),
                colorscale=[[0, _REGION_FILL], [1, _REGION_FILL]], showscale=False,
                marker={"line": {"color": _REGION_LINE, "width": 1.2}},
                text=labels, hovertemplate="%{text}<extra></extra>", name="regions",
            ))
    for layer in overlay_layers(ctx, bus_names):
        fc, names, labels = feature_collection(layer)
        if names:
            traces.append(go.Choropleth(
                geojson=fc, locations=names, z=[0] * len(names),
                colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]], showscale=False,
                marker={"line": {"color": _OVERLAY_LINE, "width": 0.6}},
                text=labels, hovertemplate="%{text}<extra></extra>", name="zones",
            ))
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


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def congestion_map(ctx, node: str, section) -> go.Figure | None:
    """Transmission branches coloured by the share of hours at their limit."""
    tables = _tables(ctx)
    if not tables:
        logger.warning("section %s: no transmission branches", section.id)
        return None
    grid_cfg = maps_config(ctx).grid
    focus = _focus(ctx)
    first_buses = next(iter(tables.values()))[1]
    extent = _extent(first_buses, focus)
    cmax = max(float(grid_cfg.congestion_scale_max), 1e-3)

    ref = 1.0
    for branches, buses, _ in tables.values():
        b = _drawable(branches, extent, buses, focus)
        if len(b):
            ref = max(ref, float(b.capacity.max()))

    fig = go.Figure()
    all_buses = set().union(*(set(t[1].index) for t in tables.values()))
    for trace in _polygon_traces(ctx, extent, all_buses):
        fig.add_trace(trace)
    _legend_widths(fig, ref)
    n_background = len(fig.data)

    groups: list[tuple[int, list[int]]] = []
    for horizon, (branches, buses, _) in tables.items():
        start = len(fig.data)
        b = _drawable(branches, extent, buses, focus)
        point = _point_branch(b)
        lines = b.loc[~point].sort_values("capacity", ascending=False)
        seg = _segments(lines, extent)
        share = (lines.share_limit / cmax).clip(0, 1)
        colors = sample_colorscale(CONGESTION_SCALE, share.tolist()) if len(lines) else []
        widths = _widths(lines.capacity, ref)
        for (name, s), color, width in zip(seg.iterrows(), colors, widths, strict=True):
            fig.add_trace(go.Scattergeo(
                lon=[s.x0, s.xm, s.x1], lat=[s.y0, s.ym, s.y1], mode="lines",
                line={"width": float(width), "color": color}, hoverinfo="skip",
                showlegend=False, name=str(name),
            ))
        if len(lines):
            net = lines.energy_fwd - lines.energy_rev
            fwd = (net >= 0).to_numpy()
            bearing = np.where(
                fwd,
                _bearing(seg.x0, seg.y0, seg.x1, seg.y1),
                _bearing(seg.x1, seg.y1, seg.x0, seg.y0),
            )
            fig.add_trace(go.Scattergeo(
                lon=seg.xm, lat=seg.ym, mode="markers",
                marker={
                    "symbol": "triangle-up", "angle": bearing.tolist(), "angleref": "north",
                    "size": (8 + 0.9 * widths).tolist(),
                    "color": (lines.share_limit * 100).tolist(),
                    "cmin": 0, "cmax": cmax * 100, "colorscale": CONGESTION_SCALE,
                    "line": {"width": 0.8, "color": "#3a3a3a"},
                    "colorbar": {"title": {"text": "Hours at the limit<br>(% of the year)", "side": "top"},
                                 "ticksuffix": "%", "len": 0.55, "x": 1.0, "y": 0.45},
                },
                text=_hover(lines), hovertemplate="%{text}<extra></extra>",
                name="branch (arrow = net flow)", showlegend=False,
            ))
        labels = _stub_labels(seg, lines) if len(lines) else None
        if labels is not None:
            fig.add_trace(labels)
        rings = b.loc[point]
        if len(rings):
            fig.add_trace(go.Scattergeo(
                lon=rings.x0, lat=rings.y0, mode="markers",
                marker={
                    "symbol": "circle-open", "size": 17,
                    "color": (rings.share_limit * 100).tolist(),
                    "cmin": 0, "cmax": cmax * 100, "colorscale": CONGESTION_SCALE,
                    "line": {"width": 3.5},
                },
                text=_hover(rings), hovertemplate="%{text}<extra></extra>",
                name="transformer (ring)", showlegend=True,
            ))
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
    focus = _focus(ctx)
    first_buses = next(iter(tables.values()))[1]
    extent = _extent(first_buses, focus)
    ref = 1.0
    for branches, buses, _ in tables.values():
        b = _drawable(branches, extent, buses, focus)
        if len(b):
            ref = max(ref, float(b.capacity.max()))

    fig = go.Figure()
    all_buses = set().union(*(set(t[1].index) for t in tables.values()))
    for trace in _polygon_traces(ctx, extent, all_buses):
        fig.add_trace(trace)
    n_background = len(fig.data)

    groups: list[tuple[int, list[int]]] = []
    for horizon, (branches, buses, _) in tables.items():
        start = len(fig.data)
        b = _drawable(branches, extent, buses, focus)
        lines = b.loc[~_point_branch(b)].sort_values("capacity", ascending=False)
        seg = _segments(lines, extent)
        for (name, s), width in zip(seg.iterrows(), 0.6 * _widths(lines.capacity, ref), strict=True):
            fig.add_trace(go.Scattergeo(
                lon=[s.x0, s.x1], lat=[s.y0, s.y1], mode="lines",
                line={"width": float(width), "color": "#bdbdbd"}, hoverinfo="skip",
                showlegend=False, name=str(name),
            ))
        labels = _stub_labels(seg, lines) if len(lines) else None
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
