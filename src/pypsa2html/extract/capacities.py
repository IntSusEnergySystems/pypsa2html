"""Electricity and heat capacities, read off the ports of every component (D27).

The older power-capacity table (:func:`pypsa2html.extract.tables.capacity_table`
with ``kind="power"``) sums ``p_nom`` per carrier from ``nodal_capacities.csv``
and restates a few carriers afterwards.  It mixes things that are not
comparable -- a CCGT's output, an electrolyser's input, a heat pump's heat
output, a transmission line, a pipeline -- and every link between two
electricity buses reads as a "capacity": in a region split into zones, the
virtual ``zone hub`` feeders (``p_nom = 1e5``) showed as 100 GW next to the
power plants.

The tables here ask one question per bus kind instead, on the solved network:

``electricity``
    What a component can deliver to (positive) or draw from (negative) the
    electricity buses (:attr:`~pypsa2html.config.CapacitiesConfig.electricity_bus_carriers`),
    in MW_e at that port.  Producers: generators and storage units on an
    electricity bus, links whose output is electricity and whose input is not
    (power plants, CHPs, fuel cells, battery dischargers, V2G).  Consumers:
    links whose input is electricity and whose output is another carrier (heat
    pumps, resistive heaters, electrolysers, EV and battery chargers, DAC).
    A link whose ports are *all* electricity buses -- transmission links,
    feeders between voltage levels, zone hubs -- moves electricity without
    producing or consuming it and is left out, as are lines, transformers and
    every component that never touches an electricity bus.
``heat``
    Thermal output capacity, MW_th, at every heat bus: links with an output
    port on a heat bus and an input that is not heat (heat pumps, boilers, the
    heat side of CHPs, resistive heaters, waste heat of conversion plants,
    thermal-store dischargers), generators on heat buses (solar thermal).

The capacity at a port is the link's nominal rating times the efficiency of
that port, ``p_nom_opt x |efficiency_i|`` (``p_nom_opt`` itself at ``bus0``).
A time-varying efficiency -- a heat pump's COP -- enters as its time mean
(weighted by the snapshot weightings), so a heat pump rated 1 MW_e with a mean
COP of 3 is 3 MW_th.  Which port is an input and which an output follows from
the sign of the efficiency *and* the direction the link runs: PyPSA-Eur's heat
pumps are reversed links (``bus0`` heat, ``bus1`` electricity, efficiency
``1/COP``, ``p_max_pu = 0``, ``p_min_pu = -1``), so ``p_nom`` is MW_th and the
electricity port is an input.  A link allowed both ways (``p_min_pu < 0 <
p_max_pu``) is counted in each direction it can produce or consume.

Every row is attributed to the location of the bus it is counted at (the
electricity or heat port), so a nuclear plant whose fuel bus sits at ``EU``
belongs to the region its electricity goes to.
"""

from __future__ import annotations

import fnmatch
import logging
from collections.abc import Iterable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: Technologies whose largest value over the horizons is below this (MW) are
#: dropped: a barrier solve leaves milliwatt-scale ``p_nom_opt`` on everything
#: it did not build, which would fill the legend with invisible bars.
MIN_MW = 0.1

#: Suffix of a technology's consuming row when the same technology also
#: produces (a link that runs both ways between electricity and a store).
INPUT_SUFFIX = " (input)"

QUANTITIES = ("electricity", "heat")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def capacities_config(ctx):
    """``ctx.config.capacities``, or the defaults for a context built without it."""
    from ..config import CapacitiesConfig

    cfg = getattr(getattr(ctx, "config", None), "capacities", None)
    return cfg if cfg is not None else CapacitiesConfig()


def excluded(names: Iterable, patterns: Iterable[str]) -> np.ndarray:
    """Boolean mask: ``True`` where a name matches one of ``patterns`` (fnmatch)."""
    patterns = [str(p) for p in patterns or ()]
    values = [str(v) for v in names]
    if not patterns:
        return np.zeros(len(values), dtype=bool)
    return np.array(
        [any(fnmatch.fnmatchcase(v, p) for p in patterns) for v in values], dtype=bool
    )


def _is_junk(carrier: str) -> bool:
    """Load shedding, vents and dumps: sinks and sources of the model, not plant."""
    from .capacity_filter import _is_junk_name

    return _is_junk_name(carrier)


def heat_bus_carriers(n, configured: Iterable[str] = ()) -> frozenset[str]:
    """Bus carriers that are delivered heat.

    ``configured`` wins when given.  Otherwise: every carrier containing
    ``heat`` (vents excluded) of a bus with a load attached, which keeps
    PyPSA-Eur's demand buses (``urban central heat``, ``rural heat``...) and
    leaves out its heat-*source* buses (``urban central geothermal heat``),
    whose generators are a potential, not plant.  Without loads in the
    network every ``heat`` carrier counts.
    """
    configured = [str(c) for c in configured or ()]
    if configured:
        return frozenset(configured)
    carriers = n.buses["carrier"].astype(str)
    candidates = {c for c in carriers.unique() if "heat" in c and "vent" not in c}
    loads = getattr(n, "loads", None)
    if loads is not None and not loads.empty and "bus" in loads.columns:
        loaded = set(carriers.reindex(pd.Index(loads["bus"].astype(str).unique())).dropna())
        with_load = candidates & loaded
        if with_load:
            return frozenset(with_load)
    return frozenset(candidates)


# ---------------------------------------------------------------------------
# One network
# ---------------------------------------------------------------------------

def _weights(n) -> pd.Series:
    w = getattr(n, "snapshot_weightings", None)
    if w is None or getattr(w, "empty", True):
        return pd.Series(1.0, index=n.snapshots)
    for column in ("generators", "objective"):
        if column in w.columns:
            return pd.to_numeric(w[column], errors="coerce").reindex(n.snapshots).fillna(1.0)
    return pd.Series(1.0, index=n.snapshots)


def _dynamic(dynamic, attr: str) -> pd.DataFrame | None:
    try:
        frame = dynamic[attr] if attr in dynamic else None
    except (KeyError, TypeError):
        frame = None
    if frame is None or getattr(frame, "empty", True):
        return None
    return frame


def _static_attr(static: pd.DataFrame, attr: str, default: float) -> pd.Series:
    if attr in static.columns:
        return pd.to_numeric(static[attr], errors="coerce").fillna(default)
    return pd.Series(default, index=static.index, dtype=float)


def _numeric(frame: pd.DataFrame) -> pd.DataFrame:
    try:
        return frame.astype(float)
    except (TypeError, ValueError):
        return frame.apply(pd.to_numeric, errors="coerce")


def _time_mean(n, static: pd.DataFrame, dynamic, attr: str, default: float) -> pd.Series:
    """Weighted time mean of ``attr`` where it varies, its static value elsewhere."""
    out = _static_attr(static, attr, default)
    frame = _dynamic(dynamic, attr)
    if frame is None:
        return out
    cols = static.index.intersection(frame.columns)
    if len(cols):
        w = _weights(n).reindex(frame.index).fillna(1.0)
        values = _numeric(frame[cols])
        valid = values.notna()
        ww = valid.mul(w, axis=0)
        mean = values.fillna(0.0).mul(w, axis=0).sum() / ww.sum().replace(0.0, np.nan)
        out.loc[cols] = mean.fillna(out.loc[cols])
    return out


def _time_extreme(static: pd.DataFrame, dynamic, attr: str, default: float, how: str) -> pd.Series:
    """Largest (``max``) or smallest (``min``) value of ``attr`` over the year."""
    out = _static_attr(static, attr, default)
    frame = _dynamic(dynamic, attr)
    if frame is None:
        return out
    cols = static.index.intersection(frame.columns)
    if len(cols):
        values = _numeric(frame[cols])
        out.loc[cols] = (values.max() if how == "max" else values.min()).fillna(out.loc[cols])
    return out


def _nominal(static: pd.DataFrame, attr: str = "p_nom") -> pd.Series:
    opt = f"{attr}_opt"
    column = opt if opt in static.columns else attr
    if column not in static.columns:
        return pd.Series(0.0, index=static.index, dtype=float)
    return pd.to_numeric(static[column], errors="coerce").fillna(0.0)


def _rows_frame(component, names, carriers, quantity, buses, mw) -> pd.DataFrame:
    return pd.DataFrame({
        "component": component,
        "name": pd.Index(names).astype(str),
        "carrier": np.asarray(carriers, dtype=object),
        "quantity": quantity,
        "bus": np.asarray(buses, dtype=object),
        "mw": np.asarray(mw, dtype=float),
    })


def _one_port_rows(n, electricity: frozenset[str], heat: frozenset[str]) -> list[pd.DataFrame]:
    """Generators and storage units sitting on an electricity or heat bus."""
    bus_carrier = n.buses["carrier"].astype(str)
    parts = []
    for component, attr in (("Generator", "generators"), ("StorageUnit", "storage_units")):
        static = getattr(n, attr, None)
        if static is None or static.empty or "bus" not in static.columns:
            continue
        carriers = static["carrier"].astype(str) if "carrier" in static.columns else pd.Series("", index=static.index)
        on = static["bus"].astype(str).map(bus_carrier)
        sign = _static_attr(static, "sign", 1.0)
        cap = _nominal(static)
        # A generator named like its bus is a commodity source (a fuel
        # potential, an import slack), not plant.
        keep = (~carriers.map(_is_junk)) & (carriers != on) & (sign >= 0) & (cap > 0)
        for quantity, kinds in (("electricity", electricity), ("heat", heat)):
            mask = keep & on.isin(kinds)
            if mask.any():
                parts.append(_rows_frame(component, static.index[mask], carriers[mask], quantity,
                                         static.loc[mask, "bus"].astype(str), cap[mask]))
    return parts


def _link_ports(links: pd.DataFrame) -> list[int]:
    ports = []
    for column in links.columns:
        if column.startswith("bus") and column[3:].isdigit():
            ports.append(int(column[3:]))
    return sorted(ports)


def _link_rows(n, electricity: frozenset[str], heat: frozenset[str]) -> list[pd.DataFrame]:
    """Every link's electricity balance and heat output, per allowed direction."""
    links = getattr(n, "links", None)
    if links is None or links.empty:
        return []
    ports = _link_ports(links)
    if not ports or 0 not in ports:
        return []
    bus_carrier = n.buses["carrier"].astype(str)
    dynamic = getattr(n, "links_t", {})
    carriers = links["carrier"].astype(str) if "carrier" in links.columns else pd.Series("", index=links.index)
    cap = _nominal(links).to_numpy()
    junk = carriers.map(_is_junk).to_numpy()

    k = len(ports)
    bus = np.empty((len(links), k), dtype=object)
    kind = np.empty((len(links), k), dtype=object)
    flow = np.zeros((len(links), k))  # MW delivered per MW of p0 (> 0 = output)
    for j, port in enumerate(ports):
        names = links[f"bus{port}"].astype(str).where(links[f"bus{port}"].notna(), "")
        present = names.isin(bus_carrier.index).to_numpy()
        bus[:, j] = names.to_numpy()
        kind[:, j] = names.map(bus_carrier).where(present, "").to_numpy()
        if port == 0:
            d = np.full(len(links), -1.0)
        else:
            attr = "efficiency" if port == 1 else f"efficiency{port}"
            d = _time_mean(n, links, dynamic, attr, 1.0 if port == 1 else 0.0).to_numpy()
        flow[:, j] = np.where(present, d, 0.0)

    is_elec = np.isin(kind, list(electricity))
    is_heat = np.isin(kind, list(heat))
    present = kind != ""
    forward = (_time_extreme(links, dynamic, "p_max_pu", 1.0, "max") > 0).to_numpy()
    backward = (_time_extreme(links, dynamic, "p_min_pu", 0.0, "min") < 0).to_numpy()

    parts = []
    for direction, allowed in ((1.0, forward), (-1.0, backward)):
        delivered = direction * flow * cap[:, None]  # MW at each port, > 0 = output
        ok = allowed & ~junk & (cap > 0)

        # -- electricity: net delivery to electricity buses -------------------
        other = (present & ~is_elec & (flow != 0)).any(axis=1)
        net = np.where(is_elec, delivered, 0.0).sum(axis=1)
        mask = ok & other & (np.abs(net) > 0)
        if mask.any():
            main = np.argmax(np.where(is_elec, np.abs(delivered), -1.0), axis=1)
            idx = np.flatnonzero(mask)
            parts.append(_rows_frame("Link", links.index[idx], carriers.to_numpy()[idx], "electricity",
                                     bus[idx, main[idx]], net[idx]))

        # -- heat: output to heat buses, from something that is not heat ------
        out = np.where(is_heat & (delivered > 0), delivered, 0.0)
        heat_out = out.sum(axis=1)
        fed = (present & ~is_heat & (delivered < 0)).any(axis=1)
        mask = ok & fed & (heat_out > 0)
        if mask.any():
            main = np.argmax(out, axis=1)
            idx = np.flatnonzero(mask)
            parts.append(_rows_frame("Link", links.index[idx], carriers.to_numpy()[idx], "heat",
                                     bus[idx, main[idx]], heat_out[idx]))
    return parts


def capacity_rows(n, *, electricity: Iterable[str], heat: Iterable[str]) -> pd.DataFrame:
    """Electricity and heat capacity rows of one network.

    Columns: ``component``, ``name``, ``carrier``, ``quantity``
    (``electricity`` | ``heat``), ``bus`` (where it is counted), ``location``
    (that bus's), ``mw`` (signed for electricity: + produces, - consumes).
    """
    electricity = frozenset(str(c) for c in electricity)
    heat = frozenset(str(c) for c in heat)
    parts = _one_port_rows(n, electricity, heat) + _link_rows(n, electricity, heat)
    columns = ["component", "name", "carrier", "quantity", "bus", "location", "mw"]
    if not parts:
        return pd.DataFrame(columns=columns)
    rows = pd.concat(parts, ignore_index=True)
    location = n.buses["location"].astype(str) if "location" in n.buses.columns else None
    rows["location"] = rows["bus"].map(location) if location is not None else rows["bus"]
    rows["location"] = rows["location"].fillna(rows["bus"]).astype(str)
    return rows[columns]


# ---------------------------------------------------------------------------
# Tables per node
# ---------------------------------------------------------------------------

def horizon_rows(ctx, horizon: int) -> pd.DataFrame | None:
    """:func:`capacity_rows` of one horizon, cached on ``ctx`` for every node."""
    files = getattr(ctx, "_files", None)
    key = ("port_capacity_rows", int(horizon))
    if isinstance(files, dict) and key in files:
        return files[key]
    try:
        n = ctx.networks[horizon]
    except Exception as exc:  # noqa: BLE001 - a missing horizon is not fatal
        logger.warning("capacities: no network for horizon %s (%s)", horizon, exc)
        rows = None
    else:
        cfg = capacities_config(ctx)
        rows = capacity_rows(
            n,
            electricity=cfg.electricity_bus_carriers,
            heat=heat_bus_carriers(n, cfg.heat_bus_carriers),
        )
    if isinstance(files, dict):
        files[key] = rows
    return rows


def _locations(ctx, node: str) -> list[str] | None:
    if hasattr(ctx, "locations_for"):
        return ctx.locations_for(node)
    if hasattr(ctx, "is_aggregate") and ctx.is_aggregate(node):
        return None
    return [str(node)]


def port_capacity_table(ctx, node: str, quantity: str) -> pd.DataFrame | None:
    """Technologies x years (MW) of ``quantity`` (``electricity`` or ``heat``).

    Rows are the display groups of the ``capacities`` view of
    ``tech_groups.csv`` (the names of the other capacity charts, so colours and
    key figures line up).  Electricity rows are signed; a technology that both
    produces and consumes keeps its consuming part as ``<name> (input)``.
    Carriers or names matched by ``capacities.exclude`` are dropped.
    """
    from ..charts.base import OMIT_GROUP, apply_tech_map, omit_carriers

    if quantity not in QUANTITIES:
        raise ValueError(f"unknown capacity quantity {quantity!r}")
    if not hasattr(ctx, "networks") or not hasattr(ctx, "horizons"):
        return None
    patterns = capacities_config(ctx).exclude
    locations = _locations(ctx, node)
    parts = []
    for horizon in ctx.horizons:
        rows = horizon_rows(ctx, horizon)
        if rows is None or rows.empty:
            continue
        sub = rows.loc[rows["quantity"] == quantity]
        if locations is not None:
            sub = sub.loc[sub["location"].isin([str(c) for c in locations])]
        if sub.empty:
            continue
        sub = sub.assign(year=str(horizon))
        parts.append(sub)
    if not parts:
        return None
    rows = pd.concat(parts, ignore_index=True)
    carriers = rows["carrier"].astype(str)
    rows = rows.loc[~omit_carriers(carriers, "capacities").to_numpy() & ~excluded(carriers, patterns)]
    if rows.empty:
        return None
    rows = rows.assign(tech=apply_tech_map(rows["carrier"].astype(str), "capacities").to_numpy())
    rows = rows.loc[(rows["tech"] != OMIT_GROUP).to_numpy() & ~excluded(rows["tech"], patterns)]
    if rows.empty:
        return None

    if quantity == "electricity":
        producing = set(rows.loc[rows["mw"] > 0, "tech"])
        consuming = rows["mw"] < 0
        rows.loc[consuming, "tech"] = [
            f"{t}{INPUT_SUFFIX}" if t in producing else t for t in rows.loc[consuming, "tech"]
        ]
    table = rows.pivot_table(index="tech", columns="year", values="mw", aggfunc="sum")
    # Solved horizons only: an exogenous base-year column has no network to
    # read, and a zero there would read as "nothing installed".
    solved = [str(h) for h in ctx.horizons]
    years = [str(y) for y in getattr(ctx, "year_columns", solved) if str(y) in solved] or solved
    table = table.reindex(columns=years).fillna(0.0)
    table = table.loc[table.abs().max(axis=1) >= MIN_MW]
    if table.empty:
        return None
    table.index = [str(i) for i in table.index]
    table.columns = [str(c) for c in table.columns]
    return table.sort_index()
