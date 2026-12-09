import geopandas as gpd
import pytest
from shapely.geometry import box

from dc_impacts import visualization
from dc_impacts.c_overlays import classify_land_use
from dc_impacts.g_land_use import calculate_buffer_land_use


def test_classifies_secondary_areas_third_spaces_and_greenery():
    source_categories = [
        "Office",
        "Institutional",
        "Regional Commercial",
        "LocalPark - Open Space",
        "Private Recreation",
        "Local Neighborhood",
        "General Bus. - Community Com.",
        "Agricultural",
        "Public Park - Open Space",
    ]
    source = gpd.GeoDataFrame(
        {"LANDUSE": source_categories},
        geometry=[box(index, 0, index + 1, 1) for index in range(len(source_categories))],
        crs="EPSG:32115",
    )

    classified = classify_land_use(source)

    assert classified["LU_CLASS"].tolist() == [
        "Secondary Areas",
        "Secondary Areas",
        "Secondary Areas",
        "Third Spaces",
        "Third Spaces",
        "Third Spaces",
        "Third Spaces",
        "Greenery",
        "Greenery",
    ]


def test_buffer_summary_reports_each_updated_land_use_class():
    buffers = gpd.GeoDataFrame(
        {"dc_id": [1], "facility_name": ["Test center"], "buffer_m": [100]},
        geometry=[box(0, 0, 100, 100)],
        crs="EPSG:32115",
    )
    land_use = gpd.GeoDataFrame(
        {
            "LU_CLASS": [
                "Residential",
                "Secondary Areas",
                "Third Spaces",
                "Greenery",
            ]
        },
        geometry=[
            box(0, 0, 50, 50),
            box(50, 0, 100, 50),
            box(0, 50, 50, 100),
            box(50, 50, 100, 100),
        ],
        crs="EPSG:32115",
    )

    summary = calculate_buffer_land_use(buffers, land_use).iloc[0]

    assert summary["residential_pct"] == pytest.approx(25)
    assert summary["secondary_areas_pct"] == pytest.approx(25)
    assert summary["third_spaces_pct"] == pytest.approx(25)
    assert summary["greenery_pct"] == pytest.approx(25)
    assert summary["land_use_coverage_pct"] == pytest.approx(100)


def test_land_use_map_legend_contains_the_new_groups(tmp_path, monkeypatch):
    land_use = gpd.GeoDataFrame(
        {
            "LU_CLASS": [
                "Secondary Areas",
                "Third Spaces",
                "Greenery",
            ]
        },
        geometry=[box(0, 0, 10, 10), box(10, 0, 20, 10), box(20, 0, 30, 10)],
        crs="EPSG:32115",
    )
    boundary = gpd.GeoDataFrame(geometry=[box(0, 0, 30, 10)], crs="EPSG:32115")
    legend_labels = []
    original_save = visualization._save

    def capture_legend(fig, output_path):
        legend_labels.extend(text.get_text() for text in fig.axes[0].get_legend().get_texts())
        original_save(fig, output_path)

    monkeypatch.setattr(visualization, "_save", capture_legend)
    visualization.plot_land_use_categories(land_use, boundary, output_path=tmp_path / "land-use.png")

    assert any(label.startswith("Secondary Areas ") for label in legend_labels)
    assert any(label.startswith("Third Spaces ") for label in legend_labels)
    assert any(label.startswith("Greenery ") for label in legend_labels)
