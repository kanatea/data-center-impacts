"""Create impact buffers around data-center point locations."""

import logging
from collections.abc import Iterable
from numbers import Real
from pathlib import Path

import geopandas as gpd

logger = logging.getLogger(__name__)

def validate_metric_crs(gdf: gpd.GeoDataFrame, layer_name: str) -> None:
    if gdf.crs is None:
        raise ValueError(f"{layer_name} has no CRS.")
    if not gdf.crs.is_projected:
        raise ValueError(f"{layer_name} must use a projected CRS in metres.")

    axis_info = gdf.crs.axis_info
    if not axis_info or axis_info[0].unit_name.lower() not in ("metre", "meter"):
        raise ValueError(f"{layer_name} must use a projected CRS in metres.")


def build_data_center_buffers(
    data_centers: gpd.GeoDataFrame,
    distances_m: Iterable[Real],
) -> gpd.GeoDataFrame:
    """Return one full circular buffer per data center and requested distance."""
    if data_centers.empty:
        raise ValueError("No data-center points are available to buffer.")
    if "dc_id" not in data_centers.columns:
        raise ValueError("Data-center layer must contain a 'dc_id' column.")

    validate_metric_crs(data_centers, "Data-center layer")
    if data_centers.geometry.isna().any() or data_centers.geometry.is_empty.any():
        raise ValueError("Data-center layer contains missing or empty geometries.")
    if not data_centers.geometry.geom_type.eq("Point").all():
        raise ValueError("All data-center geometries must be Points.")

    distances = list(distances_m)
    if not distances:
        raise ValueError("At least one buffer distance is required.")
    if any(
        isinstance(distance, bool)
        or not isinstance(distance, Real)
        or not 0 < distance < float("inf")
        for distance in distances
    ):
        raise ValueError("Buffer distances must be positive finite numbers in metres.")

    attribute_columns = [column for column in data_centers.columns if column != data_centers.geometry.name]
    records = []
    for _, center in data_centers.iterrows():
        attributes = center[attribute_columns].to_dict()
        for distance in distances:
            records.append({
                **attributes,
                "buffer_m": distance,
                "geometry": center.geometry.buffer(distance),
            })

    return gpd.GeoDataFrame(records, geometry="geometry", crs=data_centers.crs)


def save_data_center_buffers(
    buffers: gpd.GeoDataFrame,
    output_path: str | Path,
) -> Path:
    """Write full buffer geometries to GeoJSON for downstream mapping and analysis."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.unlink(missing_ok=True)
    buffers.to_file(output_path, driver="GeoJSON")
    logger.info("Saved %s data-center buffers to %s", len(buffers), output_path.name)
    return output_path


def create_data_center_buffers(
    data_centers_path: str | Path,
    output_path: str | Path,
    distances_m: Iterable[Real],
) -> Path:
    """Read data centers, construct their buffers, and save the resulting layer."""
    data_centers = gpd.read_file(data_centers_path)
    buffers = build_data_center_buffers(data_centers, distances_m)
    return save_data_center_buffers(buffers, output_path)
