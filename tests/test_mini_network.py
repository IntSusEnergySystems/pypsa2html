"""Tests against the synthetic ``tests/data/mini.nc`` (no full model required)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from pypsa2html.charts.maps_pipes import _vendored_group_pipes
from pypsa2html.extract.balance import energy_balance
from pypsa2html.nodes import NodeResolver, detect_locations

MINI_NC = Path(__file__).parent / "data" / "mini.nc"


@pytest.fixture(scope="module")
def mini_network():
    pytest.importorskip("pypsa")
    if not MINI_NC.is_file():
        pytest.skip("tests/data/mini.nc missing — run make_mini_network.py")
    import pypsa

    return pypsa.Network(MINI_NC)


def test_mini_network_is_small():
    assert MINI_NC.is_file()
    assert MINI_NC.stat().st_size < 500_000


def test_detect_locations_on_mini(mini_network):
    locs = detect_locations(mini_network)
    assert "AA" in locs
    assert "BB" in locs
    assert "EU" not in locs  # pseudo / hub location filtered


def test_node_resolver_maps_buses(mini_network):
    resolver = NodeResolver(mini_network, "location")
    names = pd.Series(["AA", "BB H2"], index=["AA", "BB H2"])
    bus_nodes = resolver.bus_nodes(names)
    assert bus_nodes["AA"] == "AA"
    assert bus_nodes["BB H2"] == "BB"


def test_energy_balance_ac_on_mini(mini_network):
    resolver = NodeResolver(mini_network, "location")
    ctx = SimpleNamespace(
        networks={2030: mini_network},
        resolver=lambda horizon: resolver,
        is_aggregate=lambda node: False,
        is_study_wide=lambda node: False,
        locations_for=lambda node: [node],
        members_of=lambda node: None,
        config=SimpleNamespace(model=SimpleNamespace()),
        taxonomy=SimpleNamespace(),
        _files={},
    )
    balance = energy_balance(ctx, "AA", "AC", 2030)
    assert balance is not None
    assert not balance.empty
    assert len(balance) == len(mini_network.snapshots)


def test_group_pipes_on_mini_h2_links(mini_network):
    h2 = mini_network.links.carrier.str.contains("H2 pipeline", na=False)
    grouped = _vendored_group_pipes(mini_network.links.loc[h2])
    assert len(grouped) == 1
    assert grouped["p_nom_opt"].iloc[0] == pytest.approx(1500.0)


# -- key-figure extractors on a real network -----------------------------------

def _kf_ctx(network):
    from pypsa2html.nodes import build_node_set

    resolver = NodeResolver(network, "location")
    nodes = build_node_set(["AA", "BB"], focus="AA", aggregate_code="ALL")
    return SimpleNamespace(
        horizons=[2030],
        networks={2030: network},
        resolver=lambda horizon: resolver,
        nodes=nodes,
        locations_for=nodes.locations_for,
        config=SimpleNamespace(features=SimpleNamespace(price_abs_cap=1e4)),
        _files={},
    )


def test_annual_balance_by_raw_carrier(mini_network):
    import numpy as np

    from pypsa2html.extract.balance import annual_balance

    tables = annual_balance(_kf_ctx(mini_network), "electricity")
    aa = tables["AA"]["2030"]
    profile = mini_network.generators_t.p_max_pu["AA solar"]
    assert aa["supply:CCGT"] == pytest.approx(200.0 * 24)
    assert aa["supply:solar"] == pytest.approx(float((profile * 600).sum()))
    assert aa["withdrawal:DC"] == pytest.approx(150.0 * 24)
    assert aa["curtailment:solar"] == pytest.approx(float((profile * 200).sum()))
    assert aa["potential:solar"] == pytest.approx(float((profile * 800).sum()))
    assert tables["BB"]["2030"]["supply:DC"] == pytest.approx(142.5 * 24)
    # Study-wide: both ends of the DC link fall inside, only its losses remain.
    assert tables["ALL"]["2030"]["withdrawal:DC"] == pytest.approx(7.5 * 24)
    assert np.isfinite(tables["ALL"]["2030"]).all()


def test_price_stats_per_node_and_load_weighted_for_groups(mini_network):
    import numpy as np

    from pypsa2html.extract.prices import price_stats

    n = mini_network.copy()
    prices = pd.DataFrame(index=n.snapshots, columns=n.buses.index, dtype=float)
    prices["AA"] = 50.0
    prices["BB"] = 100.0
    prices.loc[n.snapshots[:3], "AA"] = 250.0
    prices["AA gas"] = 1e6        # an empty-bus dual, dropped by the cap
    n.buses_t["marginal_price"] = prices.fillna(0.0)
    stats = price_stats(_kf_ctx(n), "electricity")
    aa = stats["AA"]["2030"]
    assert aa["mean"] == pytest.approx((21 * 50 + 3 * 250) / 24)
    assert aa["hours_above_200"] == 3.0
    assert stats["BB"]["2030"]["mean"] == pytest.approx(100.0)
    both = stats["ALL"]["2030"]["mean"]
    assert stats["AA"]["2030"]["mean"] < both < 100.0
    assert np.isfinite(both)


def test_global_table_reads_objective_and_duals(mini_network):
    from pypsa2html.metrics import global_table

    gc = pd.DataFrame({"mu": [-120.0, 3.0]}, index=["CO2Limit", "biomass limit"])
    proxy = SimpleNamespace(objective=1.5e9, global_constraints=gc)
    ctx = _kf_ctx(mini_network)
    ctx.networks = {2030: proxy}
    assert global_table(ctx, "objective").loc["objective", "2030"] == 1.5e9
    duals = global_table(ctx, "constraints")
    assert duals.loc["CO2Limit", "2030"] == -120.0


def _zoned_network():
    """Region AA: a hub that feeds all consumers, two zones and an island without any."""
    pypsa = pytest.importorskip("pypsa")

    n = pypsa.Network(snapshots=pd.date_range("2030-01-01", periods=4, freq="h"))
    for bus, carrier, loc in [
        ("AA", "AC", "AA"), ("AA_1", "AC", "AA"), ("AA_2", "AC", "AA"), ("AA island", "AC", "AA"),
        ("AA low voltage", "low voltage", "AA"), ("BB", "AC", "BB"),
    ]:
        n.add("Bus", bus, carrier=carrier, location=loc)
    n.add("Link", "AA grid", bus0="AA", bus1="AA low voltage", carrier="electricity distribution grid", p_nom=100)
    n.add("Load", "AA homes", bus="AA low voltage", p_set=[10.0, 20.0, 30.0, 40.0])
    n.add("Load", "BB homes", bus="BB", p_set=50.0)
    n.buses_t["marginal_price"] = pd.DataFrame(
        {"AA": [80.0, 90, 100, 110], "AA_1": 60.0, "AA_2": 70.0, "AA island": 0.0, "AA low voltage": 95.0, "BB": 50.0},
        index=n.snapshots,
    )
    return n


def test_a_region_in_zones_has_the_price_of_the_buses_that_supply_it():
    from pypsa2html.extract.prices import price_stats

    stats = price_stats(_kf_ctx(_zoned_network()), "electricity")
    aa = stats["AA"]["2030"]
    assert aa["mean"] == pytest.approx(95.0)            # the hub, not the mean of four buses
    assert aa["load_weighted_mean"] == pytest.approx((80 * 10 + 90 * 20 + 100 * 30 + 110 * 40) / 100)
    # Each region weighs by its own load, whatever its number of buses.
    assert stats["ALL"]["2030"]["load_weighted_mean"] == pytest.approx(
        ((80 * 10 + 90 * 20 + 100 * 30 + 110 * 40) + 50 * 200) / 300
    )


def test_a_load_that_no_price_bus_feeds_counts_for_its_whole_location():
    from pypsa2html.extract.prices import price_stats

    n = _zoned_network()
    n.remove("Link", "AA grid")
    aa = price_stats(_kf_ctx(n), "electricity")["AA"]["2030"]
    assert aa["mean"] == pytest.approx((95.0 + 60 + 70 + 0) / 4)


def test_the_largest_link_decides_which_bus_supplies_a_load():
    from pypsa2html.extract.prices import price_stats

    n = _zoned_network()
    n.add("Link", "AA_1 grid", bus0="AA_1", bus1="AA low voltage", carrier="electricity distribution grid", p_nom=300)
    assert price_stats(_kf_ctx(n), "electricity")["AA"]["2030"]["mean"] == pytest.approx(60.0)


def _priced(network, spike):
    """Prices of 50, one hour at ``spike`` on AA, an empty bus at 1e6."""
    n = network.copy()
    prices = pd.DataFrame(0.0, index=n.snapshots, columns=n.buses.index)
    prices["AA"] = 50.0
    prices.loc[n.snapshots[5], "AA"] = spike
    prices["AA gas"] = 1e6
    n.buses_t["marginal_price"] = prices
    return n


def test_the_extreme_hours_are_recorded_with_what_the_means_need(mini_network):
    from pypsa2html.extract.prices import price_extremes, price_stats, without_hours

    ctx = _kf_ctx(_priced(mini_network, 9000.0))
    record = price_extremes(ctx, "electricity")["AA"]["2030"]
    stats = price_stats(ctx, "electricity")["AA"]["2030"]
    snapshot = str(mini_network.snapshots[5])
    assert record["extremes"][0][:3] == [snapshot, 9000.0, 1.0]
    assert record["hours"] == 24.0
    assert stats["mean"] == pytest.approx((23 * 50 + 9000) / 24)

    out = without_hours(stats, record, {snapshot})
    assert out["mean"] == pytest.approx(50.0)
    assert out["load_weighted_mean"] == pytest.approx(50.0)
    assert out["hours_above_200"] == 0.0
    # An hour this run does not list is an ordinary one: nothing changes.
    pd.testing.assert_series_equal(without_hours(stats, record, {"1999-01-01"}), stats)


def test_a_dropped_hour_is_listed_and_an_empty_bus_is_not(mini_network, monkeypatch):
    from pypsa2html.extract import prices

    record = prices.price_extremes(
        _kf_ctx(_priced(mini_network, 2e4)), "electricity"
    )["AA"]["2030"]
    assert record["extremes"][0][1] is None and record["hours"] == 23.0
    # A price above the cap all year long is the dual of an empty bus.
    monkeypatch.setattr(prices, "EXTREME_HOURS", 5)
    assert "AA" not in prices.price_extremes(_kf_ctx(_priced(mini_network, 1.0)), "gas")


def test_a_bus_without_a_valid_price_does_not_weigh_in_its_region():
    from pypsa2html.extract.prices import _regional

    index = pd.RangeIndex(2)
    price = pd.DataFrame({"z1": [40.0, float("nan")], "z2": [80.0, 80.0]}, index=index)
    load = pd.DataFrame({"z1": [300.0, 300.0], "z2": [100.0, 100.0]}, index=index)
    assert _regional(price, load).tolist() == pytest.approx([50.0, 80.0])
