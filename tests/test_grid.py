"""Transmission branches of a zonal network: statistics, exchange, maps (D26).

The network is built in memory: region ``AA`` split into two zones with a
380 kV and a 150 kV bus each (transformers between them, a hub link from the
regional bus), a neighbour ``BB`` behind a DC link and its ``-reversed`` twin,
and ``CC`` fed from a zone through an AC-AC link (the Brussels case). Flows and
prices are set by hand, so every number below is known exactly.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pypsa = pytest.importorskip("pypsa")

from pypsa2html.config import GridMapConfig, MapsConfig  # noqa: E402
from pypsa2html.extract.balance import (  # noqa: E402
    branch_carriers,
    energy_balance,
    import_export_series,
    transmission_links,
)
from pypsa2html.extract.grid import branch_table, bus_table, focus_mask  # noqa: E402
from pypsa2html.nodes import NodeResolver  # noqa: E402

HOURS = 4


@pytest.fixture(scope="module")
def zonal():
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2040-01-01", periods=HOURS, freq="h"))
    buses = {
        "AA": (5.0, 50.5, 380, "AA"),
        "AA_1": (4.5, 50.4, 380, "AA"), "AA_1 HV": (4.5, 50.4, 150, "AA"),
        "AA_2": (5.5, 50.6, 380, "AA"), "AA_2 HV": (5.5, 50.6, 150, "AA"),
        "BB": (7.0, 51.0, 380, "BB"),
        "CC": (4.3, 50.8, 380, "CC"),
    }
    for name, (x, y, v, loc) in buses.items():
        n.add("Bus", name, x=x, y=y, v_nom=v, carrier="AC", location=loc)
    n.add("Bus", "AA heat", x=5.0, y=50.5, carrier="heat", location="AA")
    n.add("Line", "L12", bus0="AA_1", bus1="AA_2", s_nom=1000, s_nom_opt=1200, s_max_pu=0.5,
          x=1, r=0.1, carrier="AC")
    n.add("Line", "L12 HV", bus0="AA_1 HV", bus1="AA_2 HV", s_nom=200, s_nom_opt=200, s_max_pu=1.0,
          x=1, r=0.1, carrier="AC")
    n.add("Transformer", "AA_1 EHV-HV", bus0="AA_1", bus1="AA_1 HV", s_nom=300, s_nom_opt=300, x=0.1)
    n.add("Link", "AA hub AA_1", bus0="AA", bus1="AA_1 HV", p_nom=1e5, p_nom_opt=1e5,
          p_min_pu=-1, carrier="zone hub")
    n.add("Link", "DC1", bus0="BB", bus1="AA_2", p_nom=500, p_nom_opt=500, carrier="DC")
    n.add("Link", "DC1-reversed", bus0="AA_2", bus1="BB", p_nom=400, p_nom_opt=400, carrier="DC")
    n.add("Link", "CC feed", bus0="CC", bus1="AA_1 HV", p_nom=1e5, p_nom_opt=1e5, p_min_pu=-1,
          carrier="zone HV link")
    n.add("Link", "AA heater", bus0="AA", bus1="AA heat", p_nom=50, p_nom_opt=50,
          carrier="resistive heater")
    n.add("Generator", "AA_2 wind", bus="AA_2", p_nom=900, p_nom_opt=900, carrier="onwind")
    n.add("Load", "AA load", bus="AA", carrier="electricity")
    n.add("Load", "CC load", bus="CC", carrier="electricity")

    idx = n.snapshots
    # L12 carries 600 MW (its whole usable 1200 x 0.5) for two hours, then 0, then -300.
    l12 = pd.Series([600.0, 600.0, 0.0, -300.0], index=idx)
    hv = pd.Series([200.0, 100.0, 0.0, 0.0], index=idx)
    trafo = pd.Series([150.0, 300.0, 0.0, 0.0], index=idx)
    n.lines_t.p0 = pd.DataFrame({"L12": l12, "L12 HV": hv})
    n.lines_t.p1 = -n.lines_t.p0
    n.transformers_t.p0 = pd.DataFrame({"AA_1 EHV-HV": trafo})
    n.transformers_t.p1 = -n.transformers_t.p0
    dc = pd.Series([500.0, 0.0, 0.0, 0.0], index=idx)
    dcr = pd.Series([0.0, 0.0, 400.0, 100.0], index=idx)
    feed = pd.Series([-80.0, -80.0, -80.0, -80.0], index=idx)  # CC draws 80 MW from AA_1 HV
    hub = pd.Series([10.0, 20.0, 30.0, 40.0], index=idx)
    heater = pd.Series([5.0, 5.0, 5.0, 5.0], index=idx)
    n.links_t.p0 = pd.DataFrame({"DC1": dc, "DC1-reversed": dcr, "CC feed": feed,
                                 "AA hub AA_1": hub, "AA heater": heater})
    n.links_t.p1 = -n.links_t.p0
    n.links_t.p1["AA heater"] = -0.99 * heater
    n.generators_t.p = pd.DataFrame({"AA_2 wind": [700.0, 700.0, 300.0, 300.0]}, index=idx)
    n.loads_t.p = pd.DataFrame({"AA load": [10.0, 20.0, 30.0, 40.0], "CC load": [80.0] * 4}, index=idx)
    prices = pd.DataFrame({
        "AA": 50.0, "AA_1": 40.0, "AA_1 HV": 60.0, "AA_2": 20.0, "AA_2 HV": 30.0,
        "BB": 10.0, "CC": 60.0,
    }, index=idx)
    prices.loc[idx[3], "AA_2"] = 1e6  # an empty-bus dual: blanked by the price cap
    n.buses_t.marginal_price = prices
    return n


def test_branch_carriers_fill_transformers(zonal):
    carriers = branch_carriers(zonal.transformers, "Transformer")
    assert carriers.tolist() == ["AC"]
    assert branch_carriers(zonal.links, "Link")["DC1"] == "DC"


def test_transmission_links_are_ac_to_ac(zonal):
    links = set(transmission_links(zonal))
    assert links == {"AA hub AA_1", "DC1", "DC1-reversed", "CC feed"}


def test_exchange_ignores_internal_branches(zonal):
    resolver = NodeResolver(zonal, "location")
    aa = import_export_series(zonal, resolver, ["AA"])
    # Only the DC twins and the CC feed cross AA's boundary.
    expected = (zonal.links_t.p0["DC1"] - zonal.links_t.p0["DC1-reversed"]) + zonal.links_t.p0["CC feed"]
    pd.testing.assert_series_equal(aa, expected, check_names=False)
    cc = import_export_series(zonal, resolver, ["CC"])
    assert (cc == 80.0).all()  # the AC-AC feeder is an import, not a technology


def _ctx(network, **maps):
    resolver = NodeResolver(network, "location")
    cfg = MapsConfig(**maps)
    if not isinstance(cfg.grid, GridMapConfig):
        cfg.grid = GridMapConfig(**cfg.grid)
    return SimpleNamespace(
        horizons=[2040],
        networks={2040: network},
        resolver=lambda horizon: resolver,
        is_aggregate=lambda node: False,
        is_study_wide=lambda node: False,
        locations_for=lambda node: [node],
        members_of=lambda node: None,
        config=SimpleNamespace(
            model=SimpleNamespace(clusters="adm"),
            maps=cfg,
            features=SimpleNamespace(price_abs_cap=1e4),
            root=".",
        ),
        scenario=SimpleNamespace(name="zonal"),
        resources_dir="/nonexistent",
        taxonomy=SimpleNamespace(),
        _files={},
    )


def test_ac_dispatch_counts_the_exchange_once(zonal):
    balance = energy_balance(_ctx(zonal), "AA", "AC", 2040, min_mw=0.0)
    assert balance is not None
    assert "transmission lines" not in balance.columns
    assert "Imports_Exports" in balance.columns
    assert not any("transformer" in str(c).lower() for c in balance.columns)


def test_branch_table_numbers(zonal):
    table, curves = branch_table(zonal, limit=0.99, near=0.9,
                                 exclude_link_carriers=("zone hub",), price_cap=1e4)
    assert "AA hub AA_1" not in table.index
    assert "DC1-reversed" not in table.index  # folded into DC1
    l12 = table.loc["L12"]
    assert l12.capacity == pytest.approx(600.0)
    assert l12.built == pytest.approx(200.0)
    assert l12.hours_limit == pytest.approx(2.0)
    assert l12.mean_loading == pytest.approx((1 + 1 + 0 + 0.5) / 4)
    assert l12.energy_fwd == pytest.approx(1200 / 1e6)
    assert l12.energy_rev == pytest.approx(300 / 1e6)
    # rent: p0 (λ1 - λ0) = 600 x (20 - 40) x 2 h; the last hour's AA_2 price is blanked.
    assert l12.rent == pytest.approx(600 * (20 - 40) * 2 / 1e6)
    trafo = table.loc["AA_1 EHV-HV"]
    assert trafo.component == "Transformer"
    assert trafo.hours_limit == pytest.approx(1.0)
    assert trafo.hours_near == pytest.approx(1.0)
    dc = table.loc["DC1"]
    assert dc.capacity == pytest.approx(500.0) and dc.capacity_rev == pytest.approx(400.0)
    assert dc.hours_limit == pytest.approx(2.0)  # 500 forward, 400 back
    assert dc.energy_fwd == pytest.approx(500 / 1e6)
    assert dc.energy_rev == pytest.approx(500 / 1e6)
    curve = curves["L12"]
    assert curve[0] == pytest.approx(1.0) and curve[-1] == pytest.approx(0.0)


def test_bus_table_prices_and_focus(zonal):
    buses = bus_table(zonal, cap=1e4)
    assert buses.loc["AA_2", "price_mean"] == pytest.approx(20.0)  # the 1e6 hour is dropped
    table, _ = branch_table(zonal, exclude_link_carriers=("zone hub",))
    mask = focus_mask(table, buses, ["CC"])
    assert set(table.index[mask]) == {"CC feed"}


def test_grid_sections_render(zonal):
    from pypsa2html.charts import grid

    ctx = _ctx(zonal, focus=["AA"], grid={"exclude_link_carriers": ["zone hub"]})
    section = SimpleNamespace(id="map_grid_congestion", title="Congestion")
    fig = grid.congestion_map(ctx, "AA", section)
    assert fig is not None
    names = [t.name for t in fig.data]
    assert "transformer (ring)" in names
    # The 380 kV and 150 kV corridors between the same zones are fanned out.
    l12 = next(t for t in fig.data if t.name == "L12")
    l12hv = next(t for t in fig.data if t.name == "L12 HV")
    assert l12.lat[0] != pytest.approx(l12hv.lat[0])
    prices = grid.price_map(ctx, "AA", SimpleNamespace(id="map_grid_prices", title="Prices"))
    assert prices is not None
    marker = [t for t in prices.data if t.name == "AC bus"][0]
    # Concentric: the 380 kV disc is drawn before (under) the 150 kV one.
    sizes = list(marker.marker.size)
    assert sizes == sorted(sizes, reverse=True)
    ranking = grid.congestion_ranking(ctx, "AA", SimpleNamespace(id="r", title="Ranking"))
    assert ranking is not None
    duration = grid.loading_duration(ctx, "AA", SimpleNamespace(id="d", title="Duration"))
    assert duration is not None
    assert np.isfinite(fig.layout.geo.lonaxis.range[0])


def test_regions_file_found_in_a_parent_and_overlays_filtered(tmp_path, zonal):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    from pypsa2html.geodata import overlay_layers, regions_lonlat, regions_path

    shared = tmp_path / "resources"
    run = shared / "prefix" / "zonal"
    run.mkdir(parents=True)
    gpd.GeoDataFrame({"name": ["AA", "BB"]}, geometry=[box(4, 50, 6, 51), box(6, 50, 8, 52)],
                     crs=4326).to_file(shared / "regions_onshore_base_s_adm.geojson", driver="GeoJSON")
    zones = tmp_path / "zones.geojson"
    gpd.GeoDataFrame({"zone": ["AA_1", "AA_2", "ZZ_9"], "label": ["one", "two", "absent"]},
                     geometry=[box(4, 50, 5, 51), box(5, 50, 6, 51), box(0, 0, 1, 1)],
                     crs=4326).to_file(zones, driver="GeoJSON")
    ctx = _ctx(zonal)
    ctx.resources_dir = str(run)
    ctx.config.root = str(tmp_path)
    assert regions_path(ctx) == (shared / "regions_onshore_base_s_adm.geojson").resolve()
    assert list(regions_lonlat(ctx).index) == ["AA", "BB"]

    ctx.config.maps.overlays = [
        {"file": "zones.geojson", "name_column": "zone", "label_column": "label",
         "scenarios": ["*onal"]},
        {"file": "zones.geojson", "name_column": "zone", "scenarios": ["other_*"]},
    ]
    layers = overlay_layers(ctx, zonal.buses.index)
    assert len(layers) == 1  # the second entry is for other runs
    # AA_1 matches bus "AA_1" (and "AA_1 HV"); ZZ_9 names no bus.
    assert sorted(layers[0].index) == ["AA_1", "AA_2"]
    assert layers[0].loc["AA_1", "label"] == "one"


def test_branches_leaving_the_frame_become_labelled_stubs(zonal):
    from pypsa2html.charts import grid

    ctx = _ctx(zonal, focus=["AA"], grid={"exclude_link_carriers": ["zone hub"]})
    fig = grid.congestion_map(ctx, "AA", SimpleNamespace(id="m", title="Congestion"))
    dc = next(t for t in fig.data if t.name == "DC1")
    # BB sits at (7, 51), well outside the frame around AA: the line stops short of it.
    assert max(dc.lon) < 6.0
    labels = next(t for t in fig.data if t.name == "neighbours")
    assert "→ BB" in list(labels.text)
