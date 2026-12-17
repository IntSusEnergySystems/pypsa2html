"""Polygons for the maps page: the onshore regions and optional overlays.

Kept apart from :mod:`pypsa2html.charts.maps` (static PNG maps, cartopy) because
the interactive grid maps (:mod:`pypsa2html.charts.grid`) need the same files
in plain longitude/latitude, without cartopy.

Where the regions file is
    PyPSA-Eur writes ``regions_onshore_base_s_{clusters}.geojson`` with the
    other per-run resources, but a project that shares resources between runs
    keeps it one or two directories up (``resources/`` beside
    ``resources/<prefix>/<run>/``).  The lookup walks up from the scenario's
    resources directory to the config root, so both layouts work without a
    setting; ``maps.regions_file`` names it explicitly.  Before this lookup the
    maps page of such a project came out empty, with a warning per horizon.
"""

from __future__ import annotations

import fnmatch
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

#: Property names tried, in order, for a region's name.
NAME_COLUMNS = ("name", "NAME")


def regions_path(ctx) -> Path | None:
    """The onshore regions GeoJSON of ``ctx``'s scenario, or ``None``."""
    maps = getattr(ctx.config, "maps", None)
    configured = getattr(maps, "regions_file", None) if maps is not None else None
    root = Path(getattr(ctx.config, "root", Path.cwd()))
    if configured:
        path = (root / str(configured).format(scenario=ctx.scenario.name)).resolve()
        if path.is_file():
            return path
        logger.warning("maps.regions_file not found: %s", path)
        return None

    clusters = getattr(ctx.config.model, "clusters", "adm")
    name = f"regions_onshore_base_s_{clusters}.geojson"
    start = Path(ctx.resources_dir).resolve()
    stop = root.resolve()
    tried: list[Path] = []
    for folder in (start, *start.parents):
        candidate = folder / name
        tried.append(candidate)
        if candidate.is_file():
            return candidate
        if folder == stop or folder == folder.parent:
            break
    logger.warning(
        "regions geojson not found: %s (searched up to %s)", tried[0], tried[-1].parent
    )
    return None


def region_name_column(columns) -> str | None:
    for col in NAME_COLUMNS:
        if col in columns:
            return col
    return None


def _read(path: Path):
    import geopandas as gpd

    return gpd.read_file(path)


def regions_lonlat(ctx):
    """The regions as a GeoDataFrame in EPSG:4326 indexed by name (cached)."""
    path = regions_path(ctx)
    if path is None:
        return None
    key = ("geojson_lonlat", str(path))
    if key in ctx._files:
        return ctx._files[key]
    try:
        gdf = _read(path)
    except Exception as exc:  # noqa: BLE001 - a bad file must not sink the page
        logger.warning("could not read %s: %s", path, exc)
        ctx._files[key] = None
        return None
    col = region_name_column(gdf.columns)
    if col is None:
        logger.warning("geojson %s has no name/NAME property", path)
        ctx._files[key] = None
        return None
    gdf = gdf.set_index(col)
    if gdf.crs is not None:
        gdf = gdf.to_crs(4326)
    gdf["label"] = gdf.index.astype(str)
    ctx._files[key] = gdf
    return gdf


def focus_shapes(ctx) -> dict:
    """``maps.grid.focus_shapes`` as ``{group: geometry}`` in EPSG:4326 ({} if unset).

    Features are grouped by ``group_column`` (default ``name_column``) and
    merged, e.g. the zones of a split region dissolved into the region.
    """
    maps = getattr(ctx.config, "maps", None)
    spec = dict(getattr(getattr(maps, "grid", None), "focus_shapes", {}) or {})
    if not spec.get("file"):
        return {}
    root = Path(getattr(ctx.config, "root", Path.cwd()))
    path = (root / str(spec["file"]).format(scenario=ctx.scenario.name)).resolve()
    key = ("geojson_focus_shapes", str(path), str(spec.get("group_column")), str(spec.get("name_column")))
    if key in ctx._files:
        return ctx._files[key]
    shapes: dict = {}
    try:
        gdf = _read(path) if path.is_file() else None
    except Exception as exc:  # noqa: BLE001 - a bad file must not sink the page
        logger.warning("could not read maps.grid.focus_shapes %s: %s", path, exc)
        gdf = None
    if gdf is None:
        logger.warning("maps.grid.focus_shapes not found: %s", path)
    else:
        if gdf.crs is not None:
            gdf = gdf.to_crs(4326)
        col = spec.get("group_column") or spec.get("name_column") or region_name_column(gdf.columns)
        if col not in gdf.columns:
            logger.warning("maps.grid.focus_shapes %s has no column %r", path, col)
        else:
            from shapely.ops import unary_union

            for name, part in gdf.groupby(gdf[col].astype(str)):
                geoms = [g for g in part.geometry if g is not None and not g.is_empty]
                if geoms:
                    shapes[name] = unary_union(geoms).buffer(0)
    ctx._files[key] = shapes
    return shapes


def overlay_layers(ctx, bus_names) -> list:
    """The configured overlays, each cut to the features named after a bus.

    Returns a list of GeoDataFrames (EPSG:4326, indexed by feature name, with a
    ``label`` column).  A feature ``Z`` is kept when a bus ``Z`` or ``Z <suffix>``
    exists, so a zone file covering two regions draws only the zones of the
    region a given run splits.  An entry with ``scenarios`` (fnmatch patterns)
    applies to the matching scenarios only: two zonings may reuse a zone name
    for different shapes.
    """
    maps = getattr(ctx.config, "maps", None)
    overlays = list(getattr(maps, "overlays", []) or [])
    if not overlays:
        return []
    stems = {str(b) for b in bus_names} | {str(b).split(" ", 1)[0] for b in bus_names}
    root = Path(getattr(ctx.config, "root", Path.cwd()))
    scenario = str(getattr(getattr(ctx, "scenario", None), "name", ""))
    layers = []
    for spec in overlays:
        patterns = spec.get("scenarios")
        if patterns:
            if isinstance(patterns, str):
                patterns = [patterns]
            if not any(fnmatch.fnmatchcase(scenario, str(p)) for p in patterns):
                continue
        path = (root / str(spec["file"]).format(scenario=ctx.scenario.name)).resolve()
        key = ("geojson_overlay", str(path))
        if key not in ctx._files:
            try:
                ctx._files[key] = _read(path) if path.is_file() else None
            except Exception as exc:  # noqa: BLE001
                logger.warning("could not read overlay %s: %s", path, exc)
                ctx._files[key] = None
            if ctx._files[key] is None:
                logger.warning("maps overlay not found: %s", path)
        gdf = ctx._files[key]
        if gdf is None:
            continue
        name_col = spec.get("name_column") or region_name_column(gdf.columns)
        if name_col not in gdf.columns:
            logger.warning("overlay %s has no column %r", path, name_col)
            continue
        label_col = spec.get("label_column")
        layer = gdf.set_index(gdf[name_col].astype(str))
        layer = layer.loc[layer.index.isin(stems)].copy()
        if layer.empty:
            continue
        if layer.crs is not None:
            layer = layer.to_crs(4326)
        layer["label"] = (
            layer[label_col].astype(str) if label_col in layer.columns else layer.index
        )
        layers.append(layer)
    return layers
