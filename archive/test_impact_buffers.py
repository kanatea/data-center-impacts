import matplotlib
import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point, box

matplotlib.use("Agg")

import dc_impacts.visualization as visualization
from dc_impacts.f_dc_buffers import build_data_center_buffers
from dc_impacts.g_land_use import calculate_buffer_land_use
from dc_impacts.visualization import (
    plot_composite_sevi,
    plot_data_centers,
    plot_land_use_with_context,
)


def test_builds_each_requested_buffer_for_each_center():
    centers = gpd.GeoDataFrame(
        {"dc_id": [1, 2], "facility_name": ["A", "B"]},
        geometry=[Point(0, 0), Point(500, 0)],
        crs="EPSG:32115",
    )

    buffers = build_data_center_buffers(centers, distances_m=[90, 150, 300])

    assert len(buffers) == 6
    assert buffers.groupby("dc_id")["buffer_m"].apply(list).to_dict() == {
        1: [90, 150, 300],
        2: [90, 150, 300],
    }
    assert buffers.geometry.iloc[0].bounds == pytest.approx((-90, -90, 90, 90))


def test_builds_user_selected_buffer_distances():
    centers = gpd.GeoDataFrame(
        {"dc_id": [1]},
        geometry=[Point(0, 0)],
        crs="EPSG:32115",
    )

    buffers = build_data_center_buffers(centers, distances_m=[40, 125])

    assert buffers["buffer_m"].tolist() == [40, 125]
    assert buffers.geometry.iloc[1].bounds == pytest.approx((-125, -125, 125, 125))


def test_land_use_percentages_are_per_center_and_clipped_to_boundary():
    buffers = gpd.GeoDataFrame(
        {
            "dc_id": [1],
            "facility_name": ["A"],
            "status": ["Operating"],
            "buffer_m": [100],
        },
        geometry=[box(0, 0, 10, 10)],
        crs="EPSG:32115",
    )
    land_use = gpd.GeoDataFrame(
        {
            "LU_CLASS": [
                "Residential",
                "Secondary Areas and Third Spaces",
                "Other",
            ]
        },
        geometry=[
            box(0, 0, 5, 10),
            box(5, 0, 8, 10),
            box(8, 0, 10, 10),
        ],
        crs="EPSG:32115",
    )
    boundary = gpd.GeoDataFrame(geometry=[box(0, 0, 8, 10)], crs="EPSG:32115")

    result = calculate_buffer_land_use(buffers, land_use, boundary).iloc[0]

    assert result["residential_pct"] == pytest.approx(62.5)
    assert result["secondary_third_spaces_pct"] == pytest.approx(37.5)
    assert result["land_use_coverage_pct"] == pytest.approx(100.0)
    assert result["noise_disruption"] == "Not assessed"


def test_missing_land_use_coverage_returns_na_percentages():
    buffers = gpd.GeoDataFrame(
        {"dc_id": [1], "buffer_m": [90]},
        geometry=[Point(0, 0).buffer(90)],
        crs="EPSG:32115",
    )
    land_use = gpd.GeoDataFrame(
        {"LU_CLASS": ["Other"]},
        geometry=[box(1000, 1000, 1010, 1010)],
        crs="EPSG:32115",
    )

    result = calculate_buffer_land_use(buffers, land_use).iloc[0]

    assert pd.isna(result["residential_pct"])
    assert pd.isna(result["secondary_third_spaces_pct"])
    assert result["land_use_coverage_pct"] == 0


def test_data_center_map_plots_impact_buffers(tmp_path):
    tracts = gpd.GeoDataFrame(geometry=[box(0, 0, 1000, 1000)], crs="EPSG:32115")
    boundary = gpd.GeoDataFrame(geometry=[box(0, 0, 1000, 1000)], crs="EPSG:32115")
    data_centers = gpd.GeoDataFrame(
        {"dc_id": [1], "in_study_area": [True]},
        geometry=[Point(500, 500)],
        crs="EPSG:32115",
    )
    impact_buffers = build_data_center_buffers(data_centers, distances_m=[90, 150, 300])
    output_path = tmp_path / "data_centers_with_buffers.png"

    plot_data_centers(
        tracts=tracts,
        boundary=boundary,
        data_centers=data_centers,
        impact_buffers=impact_buffers,
        output_path=output_path,
    )

    assert output_path.exists()


def test_land_use_context_map_overlays_data_centers_and_buffers(tmp_path, monkeypatch):
    land_use = gpd.GeoDataFrame(
        {"LU_CLASS": ["Residential"]},
        geometry=[box(0, 0, 1000, 1000)],
        crs="EPSG:32115",
    )
    tracts = gpd.GeoDataFrame(geometry=[box(0, 0, 1000, 1000)], crs="EPSG:32115")
    boundary = gpd.GeoDataFrame(geometry=[box(0, 0, 1000, 1000)], crs="EPSG:32115")
    centers = gpd.GeoDataFrame(
        {"dc_id": [1], "facility_name": ["Example DC"], "in_study_area": [True]},
        geometry=[Point(500, 500)],
        crs="EPSG:32115",
    )
    buffers = build_data_center_buffers(centers, distances_m=[90, 150, 300])
    output_path = tmp_path / "data_centers_land_use_context.png"
    saved_axes = []
    original_save = visualization._save

    def capture_save(fig, path):
        saved_axes.append([axis.get_title() for axis in fig.axes])
        original_save(fig, path)

    monkeypatch.setattr(visualization, "_save", capture_save)

    plot_land_use_with_context(
        land_use=land_use,
        boundary=boundary,
        context_layers={},
        tracts=tracts,
        data_centers=centers,
        impact_buffers=buffers,
        output_path=output_path,
    )

    assert output_path.exists()
    assert len(saved_axes[0]) == 2
    assert saved_axes[0][1] == "Example DC"


def test_composite_sevi_map_overlays_data_centers_and_buffers(tmp_path):
    sevi_dir = tmp_path / "sevi"
    overlays_dir = tmp_path / "overlays"
    sevi_dir.mkdir()
    overlays_dir.mkdir()
    gpd.GeoDataFrame(
        {"composite_sevi": [0.75]},
        geometry=[box(0, 0, 1000, 1000)],
        crs="EPSG:32115",
    ).to_file(sevi_dir / "composite_sevi_demo.geojson", driver="GeoJSON")
    centers = gpd.GeoDataFrame(
        {"dc_id": [1]},
        geometry=[Point(500, 500)],
        crs="EPSG:32115",
    )
    centers.to_file(overlays_dir / "data_centers_demo.geojson", driver="GeoJSON")
    buffers = build_data_center_buffers(centers, distances_m=[90, 150, 300])
    output_path = tmp_path / "data_centers" / "data_centers_composite_sevi.png"

    plot_composite_sevi(
        area_name="demo",
        sevi_dir=sevi_dir,
        dc_dir=overlays_dir,
        title="Composite SEVI with data centers and buffers",
        output_dir=tmp_path / "data_centers",
        impact_buffers=buffers,
        output_path=output_path,
    )

    assert output_path.exists()
