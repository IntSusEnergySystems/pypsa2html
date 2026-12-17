"""Electricity transmission: branch loading, congestion and nodal prices.

One table per horizon feeds every grid section of the maps page
(:mod:`pypsa2html.charts.grid`): the congestion map, the nodal-price map, the
ranking of the busiest branches and their loading-duration curves.

What a *branch* is here
    Every ``Line`` and ``Transformer``, and every ``Link`` between two AC buses
    (:func:`~pypsa2html.extract.balance.transmission_links`) whose carrier is
    not listed in ``maps.grid.exclude_link_carriers``.  The ``-reversed`` twin
    PyPSA-Eur adds to make a link bidirectional is folded into its forward
    link: one corridor, one flow (forward minus reverse), each direction read
    against its own capacity.

Voltage
    A branch's own nominal voltage when the network carries it in a static
    column (``maps.grid.voltage_column``, ``v_nom_line`` by default), else the
    buses': the lower end of a line or link (a 150 kV corridor ending on the
    380 kV bus of a one-bus zone is a 150 kV corridor), the higher end of a
    transformer.

Loading
    ``|flow| / usable capacity``, the usable capacity being what the optimiser
    could use: ``s_nom_opt x s_max_pu`` for passive branches (``s_max_pu`` is
    PyPSA-Eur's N-1 / security margin, 0.7 by default), ``p_nom_opt x
    p_max_pu`` for links.  An hour is *at the limit* from ``maps.grid.limit``
    (0.99) of it.  With these definitions a branch that is never at its limit
    has never constrained the dispatch, whatever its mean loading.

Congestion rent
    ``-(p0 λ0 + p1 λ1)`` summed over the year: what the flow earns between the
    nodal prices of its two ends (``p1 = -p0`` on a lossless line, so the
    familiar ``p0 (λ1 − λ0)``).  On a meshed AC grid a line can carry power
    against the price difference (Kirchhoff's voltage law decides the split),
    so a few rents come out negative; their sum over the grid does not.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .balance import transmission_links

logger = logging.getLogger(__name__)

#: Points kept per loading-duration curve (sorted loading, resampled).
DURATION_POINTS = 101

_REVERSED = "-reversed"


def _weights(n) -> pd.Series:
    w = getattr(n, "snapshot_weightings", None)
    if w is None or getattr(w, "empty", True) or "generators" not in w:
        return pd.Series(1.0, index=n.snapshots)
    return pd.to_numeric(w["generators"], errors="coerce").reindex(n.snapshots).fillna(1.0)


def _series(dynamic, attr: str, names: pd.Index, snapshots) -> pd.DataFrame:
    frame = dynamic[attr] if attr in dynamic else None
    if frame is None or frame.empty:
        return pd.DataFrame(0.0, index=snapshots, columns=names)
    return frame.reindex(columns=names).fillna(0.0)


def _pu_limits(static, dynamic, attr: str, names: pd.Index, snapshots) -> pd.DataFrame:
    """Per-unit limit (``s_max_pu`` / ``p_max_pu``), time-varying where given."""
    base = static.loc[names, attr].astype(float) if attr in static else pd.Series(1.0, index=names)
    frame = pd.DataFrame(np.tile(base.to_numpy(), (len(snapshots), 1)), index=snapshots, columns=names)
    varying = dynamic[attr] if attr in dynamic else None
    if varying is not None and not varying.empty:
        cols = names.intersection(varying.columns)
        if len(cols):
            frame[cols] = varying[cols]
    return frame


def prices(n, cap: float | None = None) -> pd.DataFrame:
    """Hourly AC marginal prices, with empty-bus duals above ``cap`` blanked."""
    lmp = n.buses_t.marginal_price if "marginal_price" in n.buses_t else pd.DataFrame()
    ac = n.buses.index[n.buses.carrier == "AC"]
    lmp = lmp.reindex(columns=ac)
    if cap is not None:
        lmp = lmp.where(lmp.abs() <= cap)
    return lmp


def bus_table(n, cap: float | None = None) -> pd.DataFrame:
    """AC buses: coordinates, location, voltage and price statistics (EUR/MWh)."""
    buses = n.buses.loc[n.buses.carrier == "AC"]
    out = pd.DataFrame(index=buses.index)
    out["x"] = buses.x.astype(float)
    out["y"] = buses.y.astype(float)
    out["location"] = buses["location"].astype(str) if "location" in buses else out.index
    out["v_nom"] = buses.v_nom.astype(float) if "v_nom" in buses else np.nan
    lmp = prices(n, cap)
    if lmp.notna().any().any():
        w = _weights(n)
        valid = lmp.notna()
        ww = valid.mul(w, axis=0)
        out["price_mean"] = (lmp.fillna(0.0).mul(w, axis=0).sum() / ww.sum().replace(0, np.nan))
        out["price_p05"] = lmp.quantile(0.05)
        out["price_p50"] = lmp.quantile(0.50)
        out["price_p95"] = lmp.quantile(0.95)
    else:
        for col in ("price_mean", "price_p05", "price_p50", "price_p95"):
            out[col] = np.nan
    return out


def _fold_twins(static: pd.DataFrame) -> tuple[pd.Index, dict[str, str]]:
    """Forward links and ``{forward: reversed twin}`` for the twins present."""
    names = static.index.astype(str)
    twins = {}
    forward = []
    present = set(names)
    for name in names:
        if name.endswith(_REVERSED):
            base = name[: -len(_REVERSED)]
            if base in present:
                twins[base] = name
                continue
        forward.append(name)
    return pd.Index(forward), twins


def branch_table(
    n,
    *,
    limit: float = 0.99,
    near: float = 0.9,
    exclude_link_carriers=(),
    price_cap: float | None = None,
    voltage_column: str | None = "v_nom_line",
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """One row per transmission branch, plus its loading-duration curve.

    Columns: ``component``, ``kind`` (display type), ``carrier``, ``bus0``,
    ``bus1``, ``x0``, ``y0``, ``x1``, ``y1``, ``v_nom`` (the branch's own
    voltage, see the module docstring), ``capacity`` (usable MW, forward
    direction), ``capacity_rev`` (reverse, for folded twins), ``nominal``
    (rating before ``s_max_pu``), ``built`` (``*_nom_opt - *_nom``),
    ``mean_loading``, ``hours_limit``, ``hours_near``, ``share_limit``,
    ``energy_fwd`` / ``energy_rev`` (TWh carried bus0 → bus1 / back),
    ``rent`` (MEUR), ``mean_spread`` (mean ``|λ1 − λ0|``, EUR/MWh).
    The dict maps each branch to its sorted loading curve
    (:data:`DURATION_POINTS` points, from the busiest hour down).
    """
    snapshots = n.snapshots
    w = _weights(n)
    hours = float(w.sum()) or 1.0
    lmp = prices(n, price_cap)
    buses = n.buses
    rows = []
    curves: dict[str, np.ndarray] = {}

    def voltage(component, static, names, b0, b1) -> np.ndarray:
        if "v_nom" in buses:
            v0 = b0.map(buses.v_nom).astype(float).to_numpy()
            v1 = b1.map(buses.v_nom).astype(float).to_numpy()
            with np.errstate(invalid="ignore"):
                pick = np.fmax if component == "Transformer" else np.fmin
                fallback = pick(v0, v1)
        else:
            fallback = np.full(len(names), np.nan)
        if voltage_column and voltage_column in static.columns:
            own = pd.to_numeric(static.loc[names, voltage_column], errors="coerce").to_numpy(dtype=float)
            return np.where(np.isfinite(own) & (own > 0), own, fallback)
        return fallback

    def add(component, kind, static, names, flow0, flow1, cap_fwd, cap_rev, nominal, built):
        if not len(names):
            return
        cap_f = cap_fwd.replace(0.0, np.nan)
        cap_r = cap_rev.replace(0.0, np.nan)
        loading = (flow0.clip(lower=0) / cap_f).fillna(0.0) + ((-flow0).clip(lower=0) / cap_r).fillna(0.0)
        at_limit = loading >= limit
        at_near = loading >= near
        b0 = static.loc[names, "bus0"].astype(str)
        b1 = static.loc[names, "bus1"].astype(str)
        l0 = lmp.reindex(columns=b0.to_numpy()).to_numpy()
        l1 = lmp.reindex(columns=b1.to_numpy()).to_numpy()
        rent = -(flow0.to_numpy() * l0 + flow1.to_numpy() * l1)
        rent = np.where(np.isnan(rent), 0.0, rent)
        spread = np.abs(l1 - l0)
        frame = pd.DataFrame(index=names)
        frame["component"] = component
        frame["kind"] = kind
        frame["carrier"] = (
            static.loc[names, "carrier"].astype(str).to_numpy()
            if "carrier" in static.columns else "AC"
        )
        frame["bus0"] = b0.to_numpy()
        frame["bus1"] = b1.to_numpy()
        frame["x0"] = b0.map(buses.x).astype(float).to_numpy()
        frame["y0"] = b0.map(buses.y).astype(float).to_numpy()
        frame["x1"] = b1.map(buses.x).astype(float).to_numpy()
        frame["y1"] = b1.map(buses.y).astype(float).to_numpy()
        frame["v_nom"] = voltage(component, static, names, b0, b1)
        frame["capacity"] = cap_fwd.mean().to_numpy()
        frame["capacity_rev"] = cap_rev.mean().to_numpy()
        frame["nominal"] = nominal.to_numpy()
        frame["built"] = built.to_numpy()
        frame["mean_loading"] = (loading.mul(w, axis=0).sum() / hours).to_numpy()
        frame["hours_limit"] = at_limit.mul(w, axis=0).sum().to_numpy()
        frame["hours_near"] = at_near.mul(w, axis=0).sum().to_numpy()
        frame["share_limit"] = frame["hours_limit"] / hours
        frame["energy_fwd"] = flow0.clip(lower=0).mul(w, axis=0).sum().to_numpy() / 1e6
        frame["energy_rev"] = (-flow0).clip(lower=0).mul(w, axis=0).sum().to_numpy() / 1e6
        frame["rent"] = (rent * w.to_numpy()[:, None]).sum(axis=0) / 1e6
        frame["mean_spread"] = pd.DataFrame(spread).mean().to_numpy() if spread.size else np.nan
        rows.append(frame)
        grid = np.linspace(0.0, 1.0, DURATION_POINTS)
        values = loading.to_numpy()
        for j, name in enumerate(names):
            ordered = np.sort(values[:, j])[::-1]
            curves[str(name)] = np.interp(grid, np.linspace(0.0, 1.0, len(ordered)), ordered) \
                if len(ordered) else np.zeros(DURATION_POINTS)

    # -- lines and transformers ------------------------------------------------
    for component, static, dynamic, kind in (
        ("Line", n.lines, n.lines_t, "AC line"),
        ("Transformer", n.transformers, n.transformers_t, "transformer"),
    ):
        if static.empty:
            continue
        names = static.index
        nom = static["s_nom_opt"].astype(float) if "s_nom_opt" in static else static["s_nom"].astype(float)
        pu = _pu_limits(static, dynamic, "s_max_pu", names, snapshots)
        cap = pu.mul(nom, axis=1)
        p0 = _series(dynamic, "p0", names, snapshots)
        p1 = _series(dynamic, "p1", names, snapshots)
        built = (nom - static["s_nom"].astype(float)).clip(lower=0.0)
        add(component, kind, static, names, p0, p1, cap, cap, nom, built)

    # -- links between AC buses -------------------------------------------------
    links = n.links.loc[transmission_links(n)]
    if len(links) and exclude_link_carriers:
        links = links.loc[~links.carrier.isin(list(exclude_link_carriers))]
    if len(links):
        forward, twins = _fold_twins(links)
        nom_all = links["p_nom_opt"].astype(float) if "p_nom_opt" in links else links["p_nom"].astype(float)
        pu = _pu_limits(links, n.links_t, "p_max_pu", links.index, snapshots)
        cap_all = pu.mul(nom_all, axis=1)
        p0_all = _series(n.links_t, "p0", links.index, snapshots)
        p1_all = _series(n.links_t, "p1", links.index, snapshots)
        flow0 = p0_all[forward].copy()
        flow1 = p1_all[forward].copy()
        cap_rev = pd.DataFrame(0.0, index=snapshots, columns=forward)
        # A link with p_min_pu < 0 runs backwards on its own capacity.
        p_min = links.loc[forward, "p_min_pu"].astype(float) if "p_min_pu" in links else pd.Series(0.0, index=forward)
        cap_rev = cap_rev + pd.DataFrame(
            np.tile((-p_min.clip(upper=0) * nom_all[forward]).to_numpy(), (len(snapshots), 1)),
            index=snapshots, columns=forward,
        )
        for base, rev in twins.items():
            flow0[base] = flow0[base] - p0_all[rev]
            flow1[base] = flow1[base] - p1_all[rev]
            cap_rev[base] = cap_rev[base] + cap_all[rev]
        built = (nom_all[forward] - links.loc[forward, "p_nom"].astype(float)).clip(lower=0.0)
        kind = links.loc[forward, "carrier"].astype(str).replace({"DC": "DC link"}).to_numpy()
        add("Link", kind, links, forward, flow0, flow1, cap_all[forward], cap_rev,
            nom_all[forward], built)

    if not rows:
        return pd.DataFrame(), curves
    table = pd.concat(rows)
    table.index = table.index.astype(str)
    return table, curves


def maps_config(ctx):
    """``ctx.config.maps``, or the defaults for a context built without it."""
    from ..config import MapsConfig

    maps = getattr(getattr(ctx, "config", None), "maps", None)
    return maps if maps is not None else MapsConfig()


def grid_tables(ctx, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame, dict] | None:
    """``(branches, buses, curves)`` of one horizon, cached on ``ctx``."""
    key = ("grid_tables", int(horizon))
    if key in ctx._files:
        return ctx._files[key]
    try:
        n = ctx.networks[horizon]
    except (KeyError, FileNotFoundError) as exc:
        logger.warning("grid: no network for horizon %s: %s", horizon, exc)
        ctx._files[key] = None
        return None
    grid_cfg = maps_config(ctx).grid
    cap = getattr(getattr(ctx.config, "features", None), "price_abs_cap", None)
    branches, curves = branch_table(
        n,
        limit=float(grid_cfg.limit),
        near=float(grid_cfg.near),
        exclude_link_carriers=tuple(grid_cfg.exclude_link_carriers or ()),
        price_cap=cap,
        voltage_column=getattr(grid_cfg, "voltage_column", "v_nom_line"),
    )
    buses = bus_table(n, cap)
    result = (branches, buses, curves)
    ctx._files[key] = result
    return result


def focus_mask(branches: pd.DataFrame, buses: pd.DataFrame, focus: list[str]) -> pd.Series:
    """Branches with at least one end in a ``focus`` location (all when empty)."""
    if branches.empty or not focus:
        return pd.Series(True, index=branches.index)
    loc = buses["location"]
    inside = branches.bus0.map(loc).isin(focus) | branches.bus1.map(loc).isin(focus)
    return inside.fillna(False)
