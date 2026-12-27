"""Nodal price statistics for the key figures.

PyPSA's bus duals are hourly marginal prices.  A key figure needs a handful of
numbers per node and horizon -- the mean a consumer pays, how spiky the year
is -- not 8 760 values, so this reduces them once per horizon for every node.

Empty buses produce duals of order 1e5-1e6 EUR/MWh; :func:`sanitize_prices`
drops them (``features.price_abs_cap``) before any statistic is taken.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .tables import sanitize_prices

logger = logging.getLogger(__name__)

#: Rows of a price table, in display order.
PRICE_ROWS = (
    "mean",
    "load_weighted_mean",
    "p05",
    "median",
    "p95",
    "hours_above_100",
    "hours_above_200",
    "hours_below_1",
)


#: Hours of largest |price| recorded per node and horizon (:func:`price_extremes`).
EXTREME_HOURS = 24


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    mask = ~np.isnan(values)
    values, weights = values[mask], weights[mask]
    if not len(values) or weights.sum() <= 0:
        return float("nan")
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cum = np.cumsum(weights) / weights.sum()
    return float(values[min(np.searchsorted(cum, q, side="left"), len(values) - 1)])


def series_stats(
    price: pd.Series, weights: pd.Series, load: pd.Series | None = None
) -> dict[str, float]:
    """The :data:`PRICE_ROWS` statistics of one hourly price series.

    ``weights`` are snapshot weightings (hours per snapshot), so ``hours_*``
    are hours of the year.  ``load`` weights ``load_weighted_mean``; without
    it that row equals the time-weighted mean.
    """
    w = weights.reindex(price.index).fillna(1.0).to_numpy(dtype=float)
    p = price.to_numpy(dtype=float)
    valid = ~np.isnan(p)
    if not valid.any():
        return {row: float("nan") for row in PRICE_ROWS}
    mean = float(np.sum(p[valid] * w[valid]) / np.sum(w[valid]))
    if load is not None:
        lw = (load.reindex(price.index).fillna(0.0).clip(lower=0).to_numpy(dtype=float)) * w
        lw_valid = lw[valid]
        weighted = (
            float(np.sum(p[valid] * lw_valid) / lw_valid.sum()) if lw_valid.sum() > 0 else mean
        )
    else:
        weighted = mean
    return {
        "mean": mean,
        "load_weighted_mean": weighted,
        "p05": _weighted_quantile(p, w, 0.05),
        "median": _weighted_quantile(p, w, 0.5),
        "p95": _weighted_quantile(p, w, 0.95),
        "hours_above_100": float(np.sum(w[valid & (p > 100)])),
        "hours_above_200": float(np.sum(w[valid & (p > 200)])),
        "hours_below_1": float(np.sum(w[valid & (p < 1)])),
    }


def _bus_load(
    n, buses: pd.Index, load_buses: pd.Index, location: pd.Series
) -> pd.DataFrame:
    """Hourly load (MW) that each price bus of ``buses`` supplies.

    A consumer's price is weighted by what is drawn, and in PyPSA-Eur the
    household and tertiary electricity load sits on the ``low voltage`` bus
    while the price is read on ``AC``.  A load counts for

    1. its own bus, when that is a price bus;
    2. else the price bus whose link feeds its bus (the distribution grid; the
       largest link when there are several);
    3. else every price bus of its location, in equal parts.

    A location may hold several price buses (a region split into zones around a
    hub, two voltage levels, an offshore island): those that supply nobody
    then weigh nothing in the price of the region.
    """
    loads = n.loads.index[n.loads.bus.isin(load_buses)]
    out = pd.DataFrame(0.0, index=n.snapshots, columns=buses)
    if not len(loads):
        return out
    p = n.loads_t.p.reindex(columns=loads)
    if p.isna().all().all():
        p = n.loads_t.p_set.reindex(columns=loads).fillna(n.loads.p_set.reindex(loads))
    by_bus = p.fillna(0.0).T.groupby(n.loads.bus[loads].to_numpy()).sum().T
    links = n.links[n.links.bus0.isin(buses) & n.links.bus1.isin(load_buses)]
    size = links["p_nom_opt"].where(links["p_nom_opt"] > 0, links["p_nom"])
    feeder = links.loc[size.sort_values().index].groupby("bus1")["bus0"].last()
    for bus, series in by_bus.items():
        if bus in out:
            targets = [bus]
        elif bus in feeder.index:
            targets = [feeder[bus]]
        else:
            targets = [b for b in buses if location[b] == location.get(bus, "")]
        for target in targets:
            out[target] += series / len(targets)
    return out


def price_stats(ctx, kind: str) -> dict[str, pd.DataFrame]:
    """``{node code: table}`` of price statistics on the ``kind`` buses.

    A node with several matching buses (a group, or a region split into zones)
    gets the average price of each hour weighted by the load each bus supplies
    (:func:`_bus_load`), falling back to the plain average in hours without
    load.  ``load_weighted_mean`` weights each hour by the load drawn at the
    node on the ``kind`` buses (for electricity: ``AC`` and ``low voltage``).
    Computed by
    :func:`pypsa2html.metrics.horizon_pass` and cached on the context.
    """
    from ..metrics import horizon_pass

    key = ("price_stats", kind)
    if key not in ctx._files:
        horizon_pass(ctx, [f"price.{kind}"])
    return ctx._files[key]


def price_horizon(ctx, n, horizon: int, kind: str) -> dict[str, pd.Series]:
    """One horizon of :func:`price_stats`: ``{node code: Series}``."""
    from ..metrics import BALANCE_CARRIERS, PRICE_CARRIERS
    from .balance import bus_carriers

    carriers = bus_carriers(kind, PRICE_CARRIERS)
    load_carriers = bus_carriers(kind, BALANCE_CARRIERS)
    cap = getattr(getattr(ctx.config, "features", None), "price_abs_cap", None)
    mp = getattr(n.buses_t, "marginal_price", None)
    if mp is None or mp.empty:
        return {}
    buses = n.buses.index[n.buses.carrier.isin(carriers)].intersection(mp.columns)
    if buses.empty:
        return {}
    resolver = ctx.resolver(horizon)
    location = resolver.bus_nodes(pd.Series(buses, index=buses))
    weights = n.snapshot_weightings.generators
    prices = mp[buses].apply(sanitize_prices, cap=cap)
    load_buses = n.buses.index[n.buses.carrier.isin(load_carriers)]
    all_location = resolver.bus_nodes(pd.Series(n.buses.index, index=n.buses.index))
    bus_load = _bus_load(n, buses, load_buses, all_location)
    out: dict[str, pd.Series] = {}
    extremes = ctx._files.setdefault(("price_extremes", kind), {})
    for node in ctx.nodes:
        locations = ctx.locations_for(node.code)
        if locations is None:
            sel = buses[~location.isin(["", "EU"]).to_numpy()]
        else:
            sel = buses[location.isin(locations).to_numpy()]
        if sel.empty:
            continue
        load = bus_load[sel]
        total_load = load.sum(axis=1)
        hourly = _regional(prices[sel], load)
        out[node.code] = pd.Series(series_stats(hourly, weights, total_load), dtype=float)
        record = _extremes(_regional(mp[sel], load), hourly, weights, total_load)
        if record is not None:
            extremes.setdefault(node.code, {})[str(horizon)] = record
    return out


def _regional(prices: pd.DataFrame, load: pd.DataFrame) -> pd.Series:
    """One hourly price for several buses, weighted by the load each supplies.

    A bus without a valid price in an hour counts neither in the sum nor in the
    weights of that hour.
    """
    if prices.shape[1] == 1:
        return prices.iloc[:, 0]
    valid_load = load.where(prices.notna(), 0.0).sum(axis=1)
    weighted = (prices * load).sum(axis=1, min_count=1) / valid_load.replace(0, np.nan)
    return weighted.fillna(prices.mean(axis=1))


def _extremes(
    raw: pd.Series, kept: pd.Series, weights: pd.Series, load: pd.Series
) -> dict | None:
    """What a comparison needs to leave an hour out of the means afterwards.

    ``hours`` and ``load`` are the denominators of ``mean`` and
    ``load_weighted_mean``; ``extremes`` holds, for the :data:`EXTREME_HOURS`
    hours of largest |price|, ``[snapshot, price, hours, load x hours]``, with
    ``None`` as the price of an hour the cap dropped.  A price dropped in more
    hours than that is the dual of an empty bus, not a shortage: no record.
    """
    w = weights.reindex(kept.index).fillna(1.0).astype(float)
    energy = load.reindex(kept.index).fillna(0.0).clip(lower=0).astype(float) * w
    valid = kept.notna()
    if int((~valid).sum()) > EXTREME_HOURS:
        return None
    size = pd.to_numeric(raw, errors="coerce").abs().where(valid, np.inf)
    top = size.sort_values(ascending=False, kind="stable").index[:EXTREME_HOURS]
    return {
        "hours": float(w[valid].sum()),
        "load": float(energy[valid].sum()),
        "extremes": [
            [str(t), float(kept[t]) if valid[t] else None, float(w[t]), float(energy[t])]
            for t in top
        ],
    }


def finalize_prices(by_year: dict[str, dict[str, pd.Series]]) -> dict[str, pd.DataFrame]:
    """``{year: {node: Series}}`` -> ``{node: PRICE_ROWS x years}``."""
    nodes: dict[str, dict[str, pd.Series]] = {}
    for year, per_node in by_year.items():
        for code, series in per_node.items():
            nodes.setdefault(code, {})[year] = series
    return {code: pd.DataFrame(cols).reindex(list(PRICE_ROWS)) for code, cols in nodes.items()}


def price_extremes(ctx, kind: str) -> dict[str, dict[str, dict]]:
    """``{node code: {year: record}}`` of the hours of largest |price|.

    Filled with :func:`price_stats`; see :func:`_extremes` for the record.  It
    lets a comparison of several runs leave the same hours out of all of them.
    """
    price_stats(ctx, kind)
    return ctx._files.get(("price_extremes", kind), {})


def without_hours(stats: pd.Series, record: dict, hours: set[str]) -> pd.Series:
    """The statistics of :func:`series_stats` with ``hours`` left out.

    Exact for the two means and the ``hours_*`` counts.  The percentiles are
    kept: a few hours of a year do not move them.  Hours that ``record`` does
    not list are ordinary in this run and stay in.
    """
    out = stats.copy()
    total, energy = float(record["hours"]), float(record["load"])
    mean_sum = out.get("mean", np.nan) * total
    load_sum = out.get("load_weighted_mean", np.nan) * energy
    for snapshot, price, weight, load in record["extremes"]:
        if price is None or snapshot not in hours:
            continue
        mean_sum -= price * weight
        load_sum -= price * load
        total -= weight
        energy -= load
        for row, hit in (("hours_above_100", price > 100), ("hours_above_200", price > 200),
                         ("hours_below_1", price < 1)):
            if hit and row in out:
                out[row] -= weight
    if "mean" in out:
        out["mean"] = mean_sum / total if total > 0 else np.nan
    if "load_weighted_mean" in out:
        out["load_weighted_mean"] = load_sum / energy if energy > 0 else out.get("mean", np.nan)
    return out
