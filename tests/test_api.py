import geopandas as gpd
import pytest
from pydantic import ValidationError
from shapely.geometry import Point, box

from dc_impacts import api
from dc_impacts.api import AnalysisRequest, _geojson_for_map, _pipeline_command


def test_pipeline_command_maps_ui_options_to_cli_flags(tmp_path, monkeypatch):
    source_folder = tmp_path / "county_land_use"
    source_folder.mkdir()
    (source_folder / "parcels.geojson").touch()
    monkeypatch.setattr(api, "RAW_DIR", tmp_path)
    request = AnalysisRequest(
        state="New York",
        county="Rockland County",
        land_use_source="county_land_use",
        buffer_distances_m=[90, 300],
        contiguity="k_nearest",
        k_neighbors=6,
        w_svm=0.4,
        w_ebm=0.3,
        w_cbm=0.2,
        w_hvm=0.1,
    )

    command = _pipeline_command(request, "New York", "Rockland County")

    assert command[command.index("--state") + 1] == "New York"
    assert command[command.index("--county") + 1] == "Rockland County"
    assert command[command.index("--land_use_file") + 1] == "county_land_use"
    assert command.count("--buffer-distance") == 2
    assert command[command.index("--contiguity") + 1] == "k_nearest"
    assert command[command.index("--k-neighbors") + 1] == "6"
    assert command[command.index("--w-svm") + 1] == "0.4"
    assert command[command.index("--w-hvm") + 1] == "0.1"
    assert "--overwrite" in command
    assert "-sv" in command
    assert "-ssy" not in command


def test_analysis_request_rejects_empty_weights_or_invalid_buffers():
    with pytest.raises(ValidationError, match="At least one MCDA weight"):
        AnalysisRequest(
            state="New York",
            county="Rockland",
            w_svm=0,
            w_ebm=0,
            w_cbm=0,
            w_hvm=0,
        )

    with pytest.raises(ValidationError, match="Buffer distances must be unique"):
        AnalysisRequest(
            state="New York",
            county="Rockland",
            buffer_distances_m=[90, 90],
        )


def test_pipeline_command_can_explicitly_skip_land_use(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "RAW_DIR", tmp_path)
    request = AnalysisRequest(
        state="New York",
        county="Rockland County",
        land_use_source="none",
    )

    command = _pipeline_command(request, "New York", "Rockland County")

    assert command[command.index("--land_use_file") + 1] == "none"


def test_land_use_map_output_is_dissolved_and_reprojected(tmp_path):
    source = tmp_path / "land_use.geojson"
    gpd.GeoDataFrame(
        {
            "LU_CLASS": ["Residential", "Residential", "Industrial"],
            "parcel_id": [1, 2, 3],
        },
        geometry=[
            box(-74.2, 41.0, -74.1, 41.1),
            box(-74.1, 41.0, -74.0, 41.1),
            box(-74.0, 41.0, -73.9, 41.1),
        ],
        crs="EPSG:4326",
    ).to_file(source, driver="GeoJSON")

    result = _geojson_for_map(source, "Land use", simplify=True)

    assert result is not None
    assert result["type"] == "FeatureCollection"
    assert {feature["properties"]["LU_CLASS"] for feature in result["features"]} == {
        "Residential",
        "Industrial",
    }
    assert all("parcel_id" not in feature["properties"] for feature in result["features"])


def test_missing_optional_layer_is_returned_as_none(tmp_path):
    missing_layer = tmp_path / "land_use.geojson"

    assert _geojson_for_map(missing_layer, "Land use", simplify=True) is None


@pytest.mark.parametrize("include_lisa", [True, False])
def test_analysis_result_includes_optional_composite_lisa_and_center_status(
    tmp_path,
    monkeypatch,
    include_lisa,
):
    sevi_dir = tmp_path / "SEVI"
    overlays_dir = tmp_path / "overlays"
    spatial_dir = tmp_path / "spatial_analysis"
    sevi_dir.mkdir()
    overlays_dir.mkdir()
    spatial_dir.mkdir()
    monkeypatch.setattr(api, "SEVI_DIR", sevi_dir)
    monkeypatch.setattr(api, "OVERLAYS_DIR", overlays_dir)
    monkeypatch.setattr(api, "SPATIAL_DIR", spatial_dir)

    area_name = "rockland_ny"
    gpd.GeoDataFrame(
        {"GEOID": ["1"], "composite_sevi": [0.5], "risk_level": ["High Risk"]},
        geometry=[box(-74.2, 41.0, -74.1, 41.1)],
        crs="EPSG:4326",
    ).to_file(sevi_dir / f"composite_sevi_{area_name}.geojson", driver="GeoJSON")
    gpd.GeoDataFrame(
        {"dc_id": [1], "status": ["Operating"]},
        geometry=[Point(-74.15, 41.05)],
        crs="EPSG:4326",
    ).to_file(overlays_dir / f"data_centers_{area_name}.geojson", driver="GeoJSON")
    if include_lisa:
        gpd.GeoDataFrame(
            {"GEOID": ["1"], "lisa_cluster": ["HH"]},
            geometry=[box(-74.2, 41.0, -74.1, 41.1)],
            crs="EPSG:4326",
        ).to_file(
            spatial_dir / f"lisa_hotspots_composite_sevi_{area_name}.geojson",
            driver="GeoJSON",
        )

    job = api.AnalysisJob(
        job_id="test-job",
        state="New York",
        county="Rockland County",
        area_name=area_name,
        pipeline_command=[],
    )
    result = api._analysis_result(job)

    center = result["layers"]["data_centers"]["features"][0]
    assert center["properties"]["status"] == "Operating"
    lisa_layer = result["layers"]["composite_lisa"]
    if include_lisa:
        assert lisa_layer["features"][0]["properties"]["lisa_cluster"] == "HH"
    else:
        assert lisa_layer is None
