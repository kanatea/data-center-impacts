"""Summarize land-use area within data-center impact buffers."""

import logging
from pathlib import Path

import geopandas as gpd
import pandas as pd
from rich.console import Console
from rich.table import Table

from dc_impacts.c_overlays import (
    GREENERY,
    LAND_USE_CLASS_COL,
    SECONDARY_AREAS,
    THIRD_SPACES,
)
from dc_impacts.f_dc_buffers import validate_metric_crs

logger = logging.getLogger(__name__)

RESIDENTIAL = "Residential"
NOT_ASSESSED = "Not assessed"
CATEGORY_PERCENT_COLUMNS = {
    RESIDENTIAL: "residential_pct",
    SECONDARY_AREAS: "secondary_areas_pct",
    THIRD_SPACES: "third_spaces_pct",
    GREENERY: "greenery_pct",
}


def calculate_buffer_land_use(
    buffers: gpd.GeoDataFrame,
    land_use: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame | None = None,
) -> pd.DataFrame:
    """
    Calculate area shares for each data-center buffer.

    Percentages use the total area of classified land-use parcels intersecting the
    buffer's portion inside the study-area boundary as their denominator. Buffer
    geometries themselves are not clipped, so they remain useful for mapping.
    """
    if buffers.empty:
        raise ValueError("No impact buffers are available for land-use analysis.")
    if land_use.empty:
        raise ValueError("The classified land-use layer is empty.")
    if "dc_id" not in buffers.columns or "buffer_m" not in buffers.columns:
        raise ValueError("Buffer layer must contain 'dc_id' and 'buffer_m' columns.")
    if LAND_USE_CLASS_COL not in land_use.columns:
        raise ValueError(f"Land-use layer must contain '{LAND_USE_CLASS_COL}'.")

    validate_metric_crs(buffers, "Buffer layer")
    if land_use.crs is None:
        raise ValueError("Land-use layer has no CRS.")
    if land_use.crs != buffers.crs:
        land_use = land_use.to_crs(buffers.crs)

    boundary_geometry = None
    if boundary is not None:
        if boundary.empty:
            raise ValueError("Study-area boundary layer is empty.")
        if boundary.crs is None:
            raise ValueError("Study-area boundary layer has no CRS.")
        if boundary.crs != buffers.crs:
            boundary = boundary.to_crs(buffers.crs)
        boundary_geometry = boundary.geometry.union_all()

    index = land_use.sindex
    rows = []
    for _, buffer_row in buffers.iterrows():
        analysis_geometry = buffer_row.geometry
        if boundary_geometry is not None:
            analysis_geometry = analysis_geometry.intersection(boundary_geometry)

        areas_by_category = pd.Series(dtype="float64")
        if not analysis_geometry.is_empty:
            candidate_positions = index.query(analysis_geometry, predicate="intersects")
            if len(candidate_positions):
                candidates = land_use.iloc[candidate_positions]
                intersections = candidates.geometry.intersection(analysis_geometry)
                intersection_areas = intersections.area
                valid_area = intersection_areas > 0
                if valid_area.any():
                    area_data = pd.DataFrame({
                        "category": candidates.loc[valid_area, LAND_USE_CLASS_COL].to_numpy(),
                        "area_m2": intersection_areas.loc[valid_area].to_numpy(),
                    })
                    areas_by_category = area_data.groupby("category", dropna=False)["area_m2"].sum()

        land_use_area = float(areas_by_category.sum())
        analysis_area = float(analysis_geometry.area) if not analysis_geometry.is_empty else 0.0
        facility_name = buffer_row.get("facility_name", None)
        category_percentages = {
            column: (
                round(100 * float(areas_by_category.get(category, 0.0)) / land_use_area, 2)
                if land_use_area
                else None
            )
            for category, column in CATEGORY_PERCENT_COLUMNS.items()
        }

        rows.append({
            "dc_id": buffer_row["dc_id"],
            "facility_name": facility_name,
            "status": buffer_row.get("status", None),
            "buffer_m": buffer_row["buffer_m"],
            **category_percentages,
            "land_use_coverage_pct": round(100 * land_use_area / analysis_area, 2) if analysis_area else 0.0,
            "land_use_area_m2": round(land_use_area, 2),
            "noise_disruption": NOT_ASSESSED,
            "light_disruption": NOT_ASSESSED,
            "heat_pollution": NOT_ASSESSED,
        })

    return pd.DataFrame(rows)


def save_buffer_land_use_summary(summary: pd.DataFrame, output_path: str | Path) -> Path:
    """Save the per-data-center, per-distance land-use summary as CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False)
    logger.info("Saved buffer land-use summary to %s", output_path.name)
    return output_path


def print_buffer_land_use_table(summary: pd.DataFrame) -> None:
    """Print the land-use shares and unassessed impact placeholders to the console."""
    table = Table(title="Land Use within Data Center Impact Buffers")
    table.add_column("Data center", max_width=22, no_wrap=True, overflow="crop")
    table.add_column("Buffer (m)", justify="right")
    table.add_column("Residential (%)", justify="right")
    table.add_column("Secondary areas (%)", justify="right")
    table.add_column("Third spaces (%)", justify="right")
    table.add_column("Greenery (%)", justify="right")

    for _, row in summary.iterrows():
        name = row["facility_name"]
        if pd.isna(name) or not name:
            name = row["dc_id"]
        percentages = [
            f'{row[column]:.2f}' if pd.notna(row[column]) else "N/A"
            for column in CATEGORY_PERCENT_COLUMNS.values()
        ]
        table.add_row(str(name), str(row["buffer_m"]), *percentages)

    Console().print(table)
    Console().print(f"Noise, light, and heat fields: {NOT_ASSESSED}.")
