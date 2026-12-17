"""Transmission branches of a zonal network: statistics, exchange, maps (D26).

The network is built in memory: region ``AA`` split into two zones with a
380 kV and a 150 kV bus each (transformers between them, a hub link from the
regional bus), a neighbour ``BB`` behind a DC link and its ``-reversed`` twin,
and ``CC`` fed from a zone through an AC-AC link (the Brussels case). Flows and
prices are set by hand, so every number below is known exactly.
"""

from __future__ import annotations

import math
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
    # The 380 kV and 150 kV corridors between the same zones are bent apart,
    # both ending on the bus points.
    l12 = next(t for t in fig.data if t.name == "L12")
    l12hv = next(t for t in fig.data if t.name == "L12 HV")
    assert l12.lat[0] == pytest.approx(l12hv.lat[0])
    assert l12.lat[7] != pytest.approx(l12hv.lat[7])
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


# ---------------------------------------------------------------------------
# Map geometry and styles (D27)
# ---------------------------------------------------------------------------
#
# Region AA split into three zones: AA_1 and AA_2 with a 380 kV and a 150 kV
# bus each, AA_3 a one-bus zone (380 kV only) whose 150 kV corridor from AA_1
# carries its own voltage in ``v_nom_line``.  Three corridors join AA_1 and
# AA_2 (380 kV, 150 kV and a DC link), one joins AA_2 and AA_3.  Neighbours:
# BB (a region polygon, close), GG (a region polygon, far away across the
# sea) and HH (no polygon).

REGIONS = {
    "AA": (4.0, 50.0, 6.0, 51.0),
    "BB": (6.0, 50.0, 8.0, 52.0),
    "GG": (0.0, 51.5, 2.0, 53.0),
}


@pytest.fixture(scope="module")
def mapnet():
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2040-01-01", periods=2, freq="h"))
    buses = {
        "AA_1": (4.5, 50.4, 380, "AA"), "AA_1 HV": (4.5, 50.4, 150, "AA"),
        "AA_2": (5.5, 50.6, 380, "AA"), "AA_2 HV": (5.5, 50.6, 150, "AA"),
        "AA_3": (5.0, 50.2, 380, "AA"),
        "BB": (6.5, 50.7, 380, "BB"),
        "GG": (1.0, 52.6, 380, "GG"),
        "HH": (5.0, 46.0, 380, "HH"),
    }
    for name, (x, y, v, loc) in buses.items():
        n.add("Bus", name, x=x, y=y, v_nom=v, carrier="AC", location=loc)

    def line(name, b0, b1, s_nom, **kw):
        n.add("Line", name, bus0=b0, bus1=b1, s_nom=s_nom, s_nom_opt=s_nom, x=1, r=0.1,
              carrier="AC", **kw)

    line("L12", "AA_1", "AA_2", 2000)
    line("L12 HV", "AA_1 HV", "AA_2 HV", 300)
    line("L13 HV", "AA_1", "AA_3", 250)  # a 150 kV corridor on a 380 kV bus
    line("L23", "AA_2", "AA_3", 1500)
    line("L-GG", "AA_1", "GG", 1000)
    line("L-HH", "AA_3", "HH", 800)
    n.lines["v_nom_line"] = np.nan
    n.lines.loc["L13 HV", "v_nom_line"] = 150.0
    n.add("Link", "DC12", bus0="AA_1", bus1="AA_2", p_nom=400, p_nom_opt=400, p_min_pu=-1,
          carrier="DC")
    n.add("Link", "DC-BB", bus0="BB", bus1="AA_2", p_nom=500, p_nom_opt=500, p_min_pu=-1,
          carrier="DC")
    n.add("Transformer", "AA_1 EHV-HV", bus0="AA_1", bus1="AA_1 HV", s_nom=300, s_nom_opt=300,
          x=0.1)
    n.lines_t.p0 = pd.DataFrame({"L12": [100.0, -50.0]}, index=n.snapshots)
    n.lines_t.p1 = -n.lines_t.p0
    return n


@pytest.fixture(scope="module")
def geo_files(tmp_path_factory):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    root = tmp_path_factory.mktemp("geo")
    gpd.GeoDataFrame({"name": list(REGIONS)}, geometry=[box(*b) for b in REGIONS.values()],
                     crs=4326).to_file(root / "regions.geojson", driver="GeoJSON")
    # The same map with the split region drawn as zones named after their buses.
    zones = {"AA_1": (4.0, 50.0, 5.0, 51.0), "AA_2": (5.0, 50.0, 6.0, 51.0),
             "BB": REGIONS["BB"], "GG": REGIONS["GG"]}
    gpd.GeoDataFrame({"name": list(zones)}, geometry=[box(*b) for b in zones.values()],
                     crs=4326).to_file(root / "zoned.geojson", driver="GeoJSON")
    gpd.GeoDataFrame({"zone": ["AA_1", "AA_2"], "label": ["one", "two"]},
                     geometry=[box(4, 50, 5, 51), box(5, 50, 6, 51)],
                     crs=4326).to_file(root / "zones.geojson", driver="GeoJSON")
    return root


def _map_ctx(network, root, **maps):
    maps.setdefault("focus", ["AA"])
    maps.setdefault("regions_file", "regions.geojson")
    ctx = _ctx(network, **maps)
    ctx.config.root = str(root)
    return ctx


def _trace(fig, name):
    return next(t for t in fig.data if t.name == name)


def test_branch_voltage_column_and_fallback(mapnet):
    table, _ = branch_table(mapnet)
    assert table.loc["L13 HV", "v_nom"] == pytest.approx(150.0)  # own column
    assert table.loc["L12", "v_nom"] == pytest.approx(380.0)     # NaN there: the buses
    assert table.loc["L12 HV", "v_nom"] == pytest.approx(150.0)
    assert table.loc["AA_1 EHV-HV", "v_nom"] == pytest.approx(380.0)  # transformer: upper side
    assert table.loc["DC12", "carrier"] == "DC"
    plain, _ = branch_table(mapnet, voltage_column=None)
    assert plain.loc["L13 HV", "v_nom"] == pytest.approx(380.0)


def test_bent_corridors_end_on_the_bus_points(mapnet, geo_files):
    from pypsa2html.charts import grid

    fig = grid.congestion_map(_map_ctx(mapnet, geo_files), "AA", SimpleNamespace(id="m", title="M"))
    xy = {name: (mapnet.buses.at[name, "x"], mapnet.buses.at[name, "y"])
          for name in ("AA_1", "AA_2", "AA_3")}
    fan = {name: _trace(fig, name) for name in ("L12", "L12 HV", "DC12")}
    for trace in fan.values():
        assert (trace.lon[0], trace.lat[0]) == pytest.approx(xy["AA_1"], abs=1e-12)
        assert (trace.lon[-1], trace.lat[-1]) == pytest.approx(xy["AA_2"], abs=1e-12)
    # Three corridors: a symmetric fan, the middle one straight.
    curved = [t for t in fan.values() if len(t.lon) == grid.BEZIER_POINTS]
    straight = [t for t in fan.values() if len(t.lon) == 2]
    assert len(curved) == 2 and len(straight) == 1
    mid = ((xy["AA_1"][0] + xy["AA_2"][0]) / 2, (xy["AA_1"][1] + xy["AA_2"][1]) / 2)
    a, b = curved
    apex = grid.BEZIER_POINTS // 2
    assert (a.lon[apex] + b.lon[apex]) / 2 == pytest.approx(mid[0])
    assert (a.lat[apex] + b.lat[apex]) / 2 == pytest.approx(mid[1])
    assert a.lat[apex] != pytest.approx(b.lat[apex])
    # A single corridor stays straight.
    assert len(_trace(fig, "L23").lon) == 2
    # The arrow (hover point) of a bent corridor sits on its apex.
    arrows = _trace(fig, "branch (arrow = net flow)")
    points = set(zip(np.round(arrows.lon, 9), np.round(arrows.lat, 9), strict=True))
    for trace in curved:
        assert (round(trace.lon[apex], 9), round(trace.lat[apex], 9)) in points


def test_neighbour_branches_reach_into_the_far_region(mapnet, geo_files):
    from shapely.geometry import LineString, Point, box

    from pypsa2html.charts import grid

    ctx = _map_ctx(mapnet, geo_files, grid={"neighbour_reach_km": 40})
    fig = grid.congestion_map(ctx, "AA", SimpleNamespace(id="m", title="M"))
    gg = _trace(fig, "L-GG")
    end = (gg.lon[-1], gg.lat[-1])
    poly = box(*REGIONS["GG"])
    assert poly.contains(Point(end))                    # inside GG's polygon ...
    assert end != pytest.approx((1.0, 52.6))           # ... short of the far bus
    # ... by the configured reach, measured from where the line enters it.
    entry = poly.exterior.intersection(LineString([(4.5, 50.4), (1.0, 52.6)]))
    kx, ky = grid._km((entry.y + end[1]) / 2)
    assert math.hypot((end[0] - entry.x) * kx, (end[1] - entry.y) * ky) == pytest.approx(40, rel=0.02)
    # BB's bus is closer than the reach once inside: the DC link stops at it.
    dc = _trace(fig, "DC-BB")
    assert (dc.lon[0], dc.lat[0]) == pytest.approx((6.5, 50.7))
    # HH has no polygon: the old short stub.
    hh = _trace(fig, "L-HH")
    assert hh.lat[-1] > 49.0
    labels = _trace(fig, "neighbours")
    assert {"→ GG", "→ BB", "→ HH"} <= set(labels.text)
    # The map is widened to show the ends.
    lon0 = fig.layout.geo.lonaxis.range[0]
    assert lon0 < end[0]


def test_line_styles_and_legend(mapnet, geo_files):
    from pypsa2html.charts import grid

    fig = grid.congestion_map(_map_ctx(mapnet, geo_files), "AA", SimpleNamespace(id="m", title="M"))
    assert _trace(fig, "L12").line.dash == "solid"
    assert _trace(fig, "L12 HV").line.dash == "dash"
    assert _trace(fig, "L13 HV").line.dash == "dash"   # its own 150 kV, on 380 kV buses
    assert _trace(fig, "DC12").line.dash == "dot"
    outline = _trace(fig, "DC12 (outline)")
    assert outline.line.width > _trace(fig, "DC12").line.width
    legend = {t.name for t in fig.data if t.showlegend}
    assert {"AC ≥ 220 kV", "AC < 220 kV", "DC link"} <= legend
    # A higher threshold turns the 380 kV corridors into "lower voltage".
    ctx = _map_ctx(mapnet, geo_files, grid={"hv_threshold_kv": 400})
    fig = grid.congestion_map(ctx, "AA", SimpleNamespace(id="m", title="M"))
    assert _trace(fig, "L12").line.dash == "dash"


def test_phase_shifters_are_marked_near_the_focus_end(mapnet, geo_files):
    from pypsa2html.charts import grid

    plain = grid.congestion_map(_map_ctx(mapnet, geo_files), "AA", SimpleNamespace(id="m", title="M"))
    assert "phase-shifting transformer" not in {t.name for t in plain.data}
    ctx = _map_ctx(mapnet, geo_files, grid={"phase_shifters": ["L-GG", "AA_1 EHV-HV"]})
    fig = grid.congestion_map(ctx, "AA", SimpleNamespace(id="m", title="M"))
    pst = _trace(fig, "phase-shifting transformer")
    assert pst.marker.symbol == "diamond" and pst.showlegend
    assert len(pst.lon) == 2
    gg = _trace(fig, "L-GG")
    x, y = pst.lon[0], pst.lat[0]
    to_focus = math.hypot(x - gg.lon[0], y - gg.lat[0])
    to_far = math.hypot(x - gg.lon[-1], y - gg.lat[-1])
    assert to_focus < to_far
    assert (pst.lon[1], pst.lat[1]) == pytest.approx((4.5, 50.4))  # the ring transformer
    arrows = _trace(fig, "branch (arrow = net flow)")
    assert any("phase-shifting transformer" in t for t in arrows.text)


def test_focus_regions_filled_and_overlays_off_by_default(mapnet, geo_files):
    from pypsa2html.charts import grid

    overlays = [{"file": "zones.geojson", "name_column": "zone", "label_column": "label"}]
    ctx = _map_ctx(mapnet, geo_files, overlays=overlays)
    fig = grid.congestion_map(ctx, "AA", SimpleNamespace(id="m", title="M"))
    names = [t.name for t in fig.data]
    assert "zones" not in names
    region = _trace(fig, "region AA")
    assert region.colorscale[0][1] == grid.FOCUS_PALETTE[0]
    neutral = _trace(fig, "regions")
    assert set(neutral.locations) == {"BB", "GG"}
    assert neutral.colorscale[0][1] != region.colorscale[0][1]
    # Opt in to the overlays, and pick the focus colour.
    ctx = _map_ctx(mapnet, geo_files, overlays=overlays,
                   grid={"draw_overlays": True, "focus_colors": {"AA": "#ffeeaa"}})
    fig = grid.congestion_map(ctx, "AA", SimpleNamespace(id="m", title="M"))
    assert "zones" in [t.name for t in fig.data]
    assert _trace(fig, "region AA").colorscale[0][1] == "#ffeeaa"
    # Zone features named after their buses merge into their region.
    ctx = _map_ctx(mapnet, geo_files, regions_file="zoned.geojson")
    fig = grid.congestion_map(ctx, "AA", SimpleNamespace(id="m", title="M"))
    assert list(_trace(fig, "region AA").locations) == ["AA"]
    prices = grid.price_map(ctx, "AA", SimpleNamespace(id="p", title="P"))
    assert prices is not None and "region AA" in [t.name for t in prices.data]


def test_focus_shapes_replace_the_regions_file_polygon(mapnet, geo_files):
    """Voronoi regions can be far off (a small region drawn much larger): the
    focus fill takes exact outlines, zones dissolved by their region column."""
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box, shape

    from pypsa2html.charts import grid

    exact = geo_files / "exact.geojson"
    gpd.GeoDataFrame({"zone": ["z1", "z2"], "region": ["AA", "AA"]},
                     geometry=[box(4.2, 50.2, 4.8, 50.8), box(4.8, 50.2, 5.4, 50.8)],
                     crs=4326).to_file(exact, driver="GeoJSON")
    spec = {"file": "exact.geojson", "name_column": "zone", "group_column": "region"}
    fig = grid.congestion_map(_map_ctx(mapnet, geo_files, grid={"focus_shapes": spec}),
                              "AA", SimpleNamespace(id="m", title="M"))
    region = _trace(fig, "region AA")
    (feature,) = region.geojson["features"]
    minx, miny, maxx, maxy = shape(feature["geometry"]).bounds
    assert (minx, miny) == pytest.approx((4.2, 50.2), abs=0.02)
    assert (maxx, maxy) == pytest.approx((5.4, 50.8), abs=0.02)
    # neighbours keep the regions file
    assert set(_trace(fig, "regions").locations) == {"BB", "GG"}
