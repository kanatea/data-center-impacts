import pandas as pd
import geopandas as gpd
import pytest
from shapely.geometry import Point, box

import tests.ui as ui
from tests.ui import build_folium_map


def test_folium_map_includes_basemaps_and_impact_layers():
    sevi = gpd.GeoDataFrame(
        {"GEOID": ["36087000100"], "composite_sevi": [0.65], "risk_level": ["High Risk"]},
        geometry=[box(-74.2, 41.0, -74.0, 41.2)],
        crs="EPSG:4326",
    )
    centers = gpd.GeoDataFrame(
        {
            "dc_id": [1],
            "facility_name": ["Example Center"],
            "status": ["Proposed"],
            "operator_name": ["Example Operator"],
            "mw": [50],
            "city": ["Example City"],
        },
        geometry=[Point(-74.1, 41.1)],
        crs="EPSG:4326",
    )
    buffers = gpd.GeoDataFrame(
        {
            "dc_id": [1],
            "facility_name": ["Example Center"],
            "status": ["Proposed"],
            "buffer_m": [90],
        },
        geometry=[Point(-74.1, 41.1).buffer(0.001)],
        crs="EPSG:4326",
    )
    land_use = gpd.GeoDataFrame(
        {"LU_CLASS": ["Residential"]},
        geometry=[box(-74.15, 41.05, -74.05, 41.15)],
        crs="EPSG:4326",
    )
    buffer_summary = pd.DataFrame(
        {
            "dc_id": [1, 1],
            "buffer_m": [90, 300],
            "residential_pct": [2.0, 25.25],
            "secondary_third_spaces_pct": [3.0, 45.5],
        }
    )

    map_view = build_folium_map(
        sevi,
        centers,
        buffers,
        land_use=land_use,
    )
    rendered_map = map_view.get_root().render()

    assert "Street map" in rendered_map
    assert "World_Imagery" not in rendered_map
    assert "Composite SEVI (risk level)" in rendered_map
    assert "Land use context" in rendered_map
    assert "90 m impact buffers" in rendered_map
    assert "Example Center" in rendered_map
    for label, color in ui.RISK_LEVEL_COLORS.items():
        assert label in rendered_map
        assert color in rendered_map
    for label, color in ui.LAND_USE_COLORS.items():
        assert label in rendered_map
        assert color in rendered_map
    assert "land-use-legend" in rendered_map
    assert "No data" in rendered_map
    assert "font-size:12px;color:#111;" in rendered_map
    assert "id=\"sevi-legend\" style=\"display:none;\"" in rendered_map
    assert "id=\"land-use-legend\" style=\"display:none;" in rendered_map
    assert "legendMap.hasLayer(seviLayer)" in rendered_map
    assert "updateMapLegend" in rendered_map
    assert "overlayadd" in rendered_map
    assert "overlayremove" in rendered_map
    assert "Facility details appear in the left panel." not in rendered_map
    layer_names = [
        child.layer_name
        for child in map_view._children.values()
        if hasattr(child, "layer_name")
    ]
    assert layer_names.index("Data-center locations") < layer_names.index("90 m impact buffers")
    assert layer_names.index("90 m impact buffers") < layer_names.index("Composite SEVI (risk level)")
    assert layer_names.index("Composite SEVI (risk level)") < layer_names.index("Land use context")

    assert ui._clicked_center_id(
        {"last_object_clicked_tooltip": "Example Center [ID: 1]"},
        centers,
    ) == 1
    assert ui._buffer_land_use_300m(buffer_summary, 1)["residential_pct"] == 25.25
    assert ui._buffer_land_use_300m(buffer_summary, 1)["buffer_m"] == 300


def test_folium_map_requires_risk_level_for_composite_sevi():
    sevi = gpd.GeoDataFrame(
        {"composite_sevi": [0.65]},
        geometry=[box(-74.2, 41.0, -74.0, 41.2)],
        crs="EPSG:4326",
    )
    empty_layer = gpd.GeoDataFrame(
        geometry=gpd.GeoSeries([], crs="EPSG:4326"),
        crs="EPSG:4326",
    )

    with pytest.raises(ValueError, match="risk_level"):
        build_folium_map(sevi, empty_layer, empty_layer)


def test_clicked_map_coordinates_select_nearby_data_center():
    centers = gpd.GeoDataFrame(
        {"dc_id": [7]},
        geometry=[Point(-74.1, 41.1)],
        crs="EPSG:4326",
    )

    selected_id = ui._clicked_center_id(
        {
            "last_object_clicked": {"lat": 41.1, "lng": -74.1},
            "last_object_clicked_tooltip": (
                "Data center Example Center; Buffer radius (m): 300"
            ),
            "zoom": 10,
        },
        centers,
    )

    assert selected_id == 7


def test_study_area_catalog_provides_state_and_county_choices(tmp_path, monkeypatch):
    sevi_path = tmp_path / "composite_sevi_rockland_ny.geojson"
    gpd.GeoDataFrame(
        {
            "STATEDESC": ["New York"],
            "COUNTY": ["Rockland County"],
        },
        geometry=[box(-74.2, 41.0, -74.0, 41.2)],
        crs="EPSG:4326",
    ).to_file(sevi_path, driver="GeoJSON")
    monkeypatch.setattr(ui, "SEVI_DIR", tmp_path)

    areas = ui._available_study_areas()

    assert areas == [
        {
            "area_name": "rockland_ny",
            "state": "New York",
            "county": "Rockland County",
        }
    ]
