"""Electricity and heat capacities read off the component ports (D27).

A one-region network in memory holds one of each kind of component the
electricity chart must sort: producers (wind, a CCGT and nuclear fed from
``EU`` buses, a CHP, a battery discharger), consumers (a forward and a
PyPSA-Eur style *reversed* heat pump, a resistive heater, an electrolyser, a
battery charger, DAC drawing electricity at ``bus2``) and things that neither
produce nor consume electricity at the node (a ``zone hub`` feeder and a DC
link between two electricity buses, the distribution grid between voltage
levels, a gas boiler, a hydrogen pipeline).  Every number is known exactly.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pypsa = pytest.importorskip("pypsa")

from pypsa2html.config import CapacitiesConfig  # noqa: E402
from pypsa2html.extract.capacities import (  # noqa: E402
    capacity_rows,
    heat_bus_carriers,
    port_capacity_table,
)

HOURS = 4
COP = pd.Series([2.0, 3.0, 4.0, 3.0])  # time mean 3.0
INV_COP = 1.0 / COP                     # time mean of 1/COP


@pytest.fixture(scope="module")
def network():
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2040-01-01", periods=HOURS, freq="h"))
    idx = n.snapshots
    buses = {
        "AA": ("AC", "AA"), "AA_1": ("AC", "AA"), "AA low voltage": ("low voltage", "AA"),
        "BB": ("AC", "BB"),
        "AA heat": ("urban central heat", "AA"), "AA rural heat": ("rural heat", "AA"),
        "AA geothermal heat": ("urban central geothermal heat", "AA"),
        "AA H2": ("H2", "AA"), "BB H2": ("H2", "BB"), "AA battery": ("battery", "AA"),
        "EU gas": ("gas", "EU"), "EU uranium": ("uranium", "EU"),
        "co2 atmosphere": ("co2", "EU"), "AA co2 stored": ("co2 stored", "AA"),
    }
    for name, (carrier, loc) in buses.items():
        n.add("Bus", name, carrier=carrier, location=loc, x=5.0, y=50.0)
    for bus in ("AA", "AA heat", "AA rural heat", "AA low voltage"):
        n.add("Load", f"{bus} load", bus=bus, carrier="load " + bus)

    n.add("Generator", "AA onwind", bus="AA", carrier="onwind", p_nom=900, p_nom_opt=1000)
    n.add("Generator", "AA load shedding", bus="AA", carrier="load", p_nom=1e9)
    n.add("Generator", "AA solar thermal", bus="AA rural heat", carrier="rural solar thermal",
          p_nom_opt=30)
    n.add("Generator", "AA geothermal", bus="AA geothermal heat",
          carrier="urban central geothermal heat", p_nom_opt=500)
    n.add("Generator", "EU gas", bus="EU gas", carrier="gas", p_nom_opt=1e6)

    def link(name, **kw):
        kw.setdefault("p_nom", kw.get("p_nom_opt", 0.0))
        n.add("Link", name, **kw)

    link("AA CCGT", bus0="EU gas", bus1="AA", bus2="co2 atmosphere", carrier="CCGT",
         p_nom_opt=1000, efficiency=0.6, efficiency2=0.2)
    link("AA nuclear", bus0="EU uranium", bus1="AA_1", carrier="nuclear", p_nom_opt=3000,
         efficiency=0.33)
    link("AA CHP", bus0="EU gas", bus1="AA", bus2="AA heat", carrier="urban central gas CHP",
         p_nom_opt=100, efficiency=0.4, efficiency2=0.45)
    # PyPSA-Eur heat pump: reversed, p_nom in MW_th at bus0, electricity in at bus1.
    link("AA central HP", bus0="AA heat", bus1="AA", bus2="AA geothermal heat",
         carrier="urban central ground heat pump", p_nom_opt=60, p_max_pu=0, p_min_pu=-1,
         efficiency=1.0, efficiency2=0.5)
    # A forward heat pump: electricity in at bus0, heat out at bus1 = p_nom x COP.
    link("AA rural HP", bus0="AA low voltage", bus1="AA rural heat",
         carrier="rural air heat pump", p_nom_opt=10, efficiency=1.0)
    link("AA heater", bus0="AA", bus1="AA heat", carrier="urban central resistive heater",
         p_nom_opt=50, efficiency=0.99)
    link("AA electrolysis", bus0="AA", bus1="AA H2", carrier="H2 Electrolysis", p_nom_opt=200,
         efficiency=0.7)
    link("AA battery charger", bus0="AA", bus1="AA battery", carrier="battery charger",
         p_nom_opt=80, efficiency=0.95)
    link("AA battery discharger", bus0="AA battery", bus1="AA", carrier="battery discharger",
         p_nom_opt=84, efficiency=0.95)
    link("AA DAC", bus0="co2 atmosphere", bus1="AA co2 stored", bus2="AA", bus3="AA heat",
         carrier="DAC", p_nom_opt=10, efficiency=1.0, efficiency2=-0.3, efficiency3=-0.5)
    link("AA gas boiler", bus0="EU gas", bus1="AA heat", carrier="urban central gas boiler",
         p_nom_opt=40, efficiency=0.9)
    link("AA geothermal direct", bus0="AA geothermal heat", bus1="AA heat",
         carrier="urban central geothermal heat direct utilisation", p_nom_opt=5, efficiency=1.0)
    # Neither producing nor consuming electricity at the node:
    link("AA hub AA_1", bus0="AA", bus1="AA_1", carrier="zone hub", p_nom_opt=1e5, p_min_pu=-1)
    link("BB-AA DC", bus0="BB", bus1="AA_1", carrier="DC", p_nom_opt=500, p_min_pu=-1)
    link("AA distribution", bus0="AA", bus1="AA low voltage",
         carrier="electricity distribution grid", p_nom_opt=2000, p_min_pu=-1)
    link("H2 pipeline AA-BB", bus0="AA H2", bus1="BB H2", carrier="H2 pipeline",
         p_nom_opt=700, p_min_pu=-1)

    n.links_t.efficiency = pd.DataFrame(
        {"AA central HP": INV_COP.to_numpy(), "AA rural HP": COP.to_numpy()}, index=idx)
    n.links_t.efficiency2 = pd.DataFrame(
        {"AA central HP": (1 - INV_COP).to_numpy()}, index=idx)
    return n


def _ctx(network, **capacities):
    return SimpleNamespace(
        horizons=[2040],
        year_columns=["2040"],
        networks={2040: network},
        locations_for=lambda node: None if node == "ALL" else [node],
        is_aggregate=lambda node: node == "ALL",
        config=SimpleNamespace(capacities=CapacitiesConfig(**capacities)),
        _files={},
    )


def _elec(rows: pd.DataFrame) -> pd.Series:
    sub = rows.loc[rows.quantity == "electricity"]
    return sub.groupby("name")["mw"].sum()


def _heat(rows: pd.DataFrame) -> pd.Series:
    sub = rows.loc[rows.quantity == "heat"]
    return sub.groupby("name")["mw"].sum()


def test_heat_buses_are_the_loaded_ones(network):
    assert heat_bus_carriers(network) == {"urban central heat", "rural heat"}
    assert heat_bus_carriers(network, ["x"]) == {"x"}


def test_producers_positive_consumers_negative(network):
    rows = capacity_rows(network, electricity=CapacitiesConfig().electricity_bus_carriers,
                         heat=heat_bus_carriers(network))
    elec = _elec(rows)
    # Producers, MW_e at the electricity port.
    assert elec["AA onwind"] == pytest.approx(1000)
    assert elec["AA CCGT"] == pytest.approx(600)
    assert elec["AA nuclear"] == pytest.approx(990)
    assert elec["AA CHP"] == pytest.approx(40)
    assert elec["AA battery discharger"] == pytest.approx(84 * 0.95)
    # Consumers, MW_e drawn.
    assert elec["AA central HP"] == pytest.approx(-60 * INV_COP.mean())
    assert elec["AA rural HP"] == pytest.approx(-10)
    assert elec["AA heater"] == pytest.approx(-50)
    assert elec["AA electrolysis"] == pytest.approx(-200)
    assert elec["AA battery charger"] == pytest.approx(-80)
    assert elec["AA DAC"] == pytest.approx(-3)
    # Neither: links between electricity buses, other carriers, sinks.
    for name in ("AA hub AA_1", "BB-AA DC", "AA distribution", "AA gas boiler",
                 "H2 pipeline AA-BB", "AA load shedding", "EU gas", "AA solar thermal"):
        assert name not in elec.index, name
    # The electricity is counted where it is delivered, not at the fuel bus.
    nuclear = rows.loc[(rows.name == "AA nuclear") & (rows.quantity == "electricity")]
    assert nuclear.location.tolist() == ["AA"] and nuclear.bus.tolist() == ["AA_1"]


def test_heat_output_capacities(network):
    rows = capacity_rows(network, electricity=CapacitiesConfig().electricity_bus_carriers,
                         heat=heat_bus_carriers(network))
    heat = _heat(rows)
    assert heat["AA central HP"] == pytest.approx(60)           # reversed: p_nom is MW_th
    assert heat["AA rural HP"] == pytest.approx(10 * COP.mean())  # forward: p_nom x mean COP
    assert heat["AA CHP"] == pytest.approx(45)
    assert heat["AA heater"] == pytest.approx(49.5)
    assert heat["AA gas boiler"] == pytest.approx(36)
    assert heat["AA solar thermal"] == pytest.approx(30)
    assert heat["AA geothermal direct"] == pytest.approx(5)
    # DAC draws heat; the geothermal source generator is a potential, not plant.
    assert "AA DAC" not in heat.index
    assert "AA geothermal" not in heat.index


def test_node_tables_group_and_exclude(network):
    table = port_capacity_table(_ctx(network), "AA", "electricity")
    assert table is not None
    assert list(table.columns) == ["2040"]
    col = table["2040"]
    assert col["onshore wind"] == pytest.approx(1000)
    assert col["heat pump"] == pytest.approx(-60 * INV_COP.mean() - 10)
    assert col["electrolysis"] == pytest.approx(-200)
    assert "zone hub" not in table.index and "transmission lines" not in table.index
    assert "distribution network" not in table.index
    heat = port_capacity_table(_ctx(network), "AA", "heat")
    assert heat["2040"]["heat pump"] == pytest.approx(60 + 10 * COP.mean())
    assert heat["2040"]["gas boiler"] == pytest.approx(36)
    # The generic exclusion list: raw carriers or display names, fnmatch patterns.
    ctx = _ctx(network, exclude=["onwind", "heat*"])
    table = port_capacity_table(ctx, "AA", "electricity")
    assert "onshore wind" not in table.index and "heat pump" not in table.index
    assert "nuclear" in table.index
    # Nothing in BB but the far end of the DC link: no table.
    assert port_capacity_table(_ctx(network), "BB", "electricity") is None


def test_electricity_bus_carriers_are_configurable(network):
    # Without "low voltage" among the electricity buses, the distribution grid
    # (allowed both ways) becomes a consumer and a producer of a foreign
    # carrier, and the rural heat pump vanishes.
    rows = capacity_rows(network, electricity=["AC"], heat=heat_bus_carriers(network))
    grid = rows.loc[(rows.name == "AA distribution") & (rows.quantity == "electricity")]
    assert sorted(grid.mw) == pytest.approx([-2000, 2000])
    assert "AA rural HP" not in _elec(rows).index


def test_capacity_table_dispatches_and_summary_knows_the_kinds(network):
    from pypsa2html.extract.tables import capacity_table
    from pypsa2html.metrics import SOURCES, table_unit
    from pypsa2html.summary import NODE_TABLES

    table = capacity_table(_ctx(network), "ALL", "electricity")
    assert table is not None and (table["2040"] < 0).any() and (table["2040"] > 0).any()
    assert {"electricity", "heat"} <= set(SOURCES["capacity"]["kinds"])
    assert "capacity.electricity" in NODE_TABLES and "capacity.heat" in NODE_TABLES
    assert table_unit("capacity.heat") == "MW"


def test_bidirectional_link_counts_both_ways():
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2040-01-01", periods=2, freq="h"))
    n.add("Bus", "A", carrier="AC", location="A")
    n.add("Bus", "A store", carrier="battery", location="A")
    n.add("Link", "A storage link", bus0="A", bus1="A store", carrier="battery",
          p_nom=100, p_nom_opt=100, p_min_pu=-1, efficiency=0.9)
    ctx = _ctx(n)
    ctx.horizons = [2040]
    table = port_capacity_table(ctx, "A", "electricity")
    # Backwards, p0 = -p_nom reaches bus0 in full (PyPSA applies the
    # efficiency to the forward direction only): 100 MW out, 100 MW in.
    assert table.loc["battery", "2040"] == pytest.approx(100)
    assert table.loc["battery (input)", "2040"] == pytest.approx(-100)


def test_electricity_chart_is_signed_and_heat_chart_exists(network):
    from pypsa2html.charts import results

    ctx = _ctx(network)
    ctx.config.model = SimpleNamespace(base_year=None)
    ctx.config.output = SimpleNamespace(chart_data=False)
    section = SimpleNamespace(id="power_capacities", title="Electricity capacities", unit="GW")
    fig = results.capacities(ctx, "AA", section)
    assert fig is not None and fig.layout.barmode == "relative"
    ys = np.concatenate([np.asarray(t.y, dtype=float) for t in fig.data])
    assert ys.min() < 0 < ys.max()
    names = {t.name for t in fig.data}
    assert "zone hub" not in names
    by_tech = results.capacities_by_tech(ctx, "AA", section)
    assert by_tech is not None
    titles = [a.text for a in by_tech.layout.annotations]
    assert "Power-to-heat" in titles and "Battery" in titles
    heat = results.heat_capacities(
        ctx, "AA", SimpleNamespace(id="heat_capacities", title="Heat", unit="GW"))
    assert heat is not None
    assert {"heat pump", "CHP", "gas boiler"} <= {t.name for t in heat.data}
