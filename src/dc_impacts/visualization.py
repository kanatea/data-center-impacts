import logging
from pathlib import Path
from typing import Dict, List, Optional

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from dc_impacts.c_overlays import GREENERY, SECONDARY_AREAS, THIRD_SPACES

# Setup logging
logger = logging.getLogger(__name__)

MODULE_LABELS = {
    "SVM": "Social Vulnerability",
    "EBM": "Environmental Burden",
    "HVM": "Health Vulnerability",
    "CBM": "Climate Burden",
}

# Fixed colors -> each category looks the same on every map
LAND_USE_COLORS = {
    "Residential": "#f2c14e",
    SECONDARY_AREAS: "#e66101",
    THIRD_SPACES: "#1b9e77",
    GREENERY: "#66a61e",
    "Industrial": "#7b3294",
    "Transportation": "#8c8c8c",
    "Other": "#e3e3e3",
    "Unclassified": "#ff00ff",
}
BACKGROUND_COLOR = "#f0f0f0"

# Context layer styles: (keyword in layer name, color, legend label, draw order).
# Checked top to bottom, first match wins ("major_lake" before "lake").
# Draw order: parks first, then lakes on top of parks, streams last.
CONTEXT_STYLES = [
    ("state_park", "#1b7837", "State parks", 0),
    ("county_park", "#7fbf7b", "County parks", 1),
    ("park", "#5aae61", None, 1),
    ("major_lake", "#08519c", "Major lakes", 3),
    ("lake", "#6baed6", "Lakes", 2),
    ("stream", "#4292c6", "Streams", 4),
]


def _save(fig, output_path: Optional[Path]):
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info(f"Visualization saved to {output_path}")
    plt.close(fig)


def _pretty(name: str) -> str:
    return name.replace("_", " ").title()


def _context_style(name: str, fallback_index: int) -> dict:
    for keyword, color, label, order in CONTEXT_STYLES:
        if keyword in name:
            return {"color": color, "label": label or _pretty(name), "order": order}
    return {"color": plt.cm.tab10(fallback_index % 10), "label": _pretty(name), "order": len(CONTEXT_STYLES)}


def _impact_buffer_styles(
    impact_buffers: gpd.GeoDataFrame | None,
) -> tuple[list[float], dict[float, tuple[float, float, float, float]]]:
    if impact_buffers is None or impact_buffers.empty:
        return [], {}
    if "buffer_m" not in impact_buffers.columns:
        raise ValueError("Impact-buffer layer must contain a 'buffer_m' column.")

    distances = sorted(impact_buffers["buffer_m"].dropna().unique())
    colors = {
        distance: plt.cm.viridis(index / max(len(distances) - 1, 1))
        for index, distance in enumerate(distances)
    }
    return distances, colors


def _plot_impact_buffers(
    ax,
    impact_buffers: gpd.GeoDataFrame,
    distances: list[float],
    colors: dict[float, tuple[float, float, float, float]],
    zorder: int = 2,
) -> list[Patch]:
    handles = []
    for distance in reversed(distances):
        layer = impact_buffers[impact_buffers["buffer_m"] == distance]
        if layer.empty:
            continue
        color = colors[distance]
        fill = (*color[:3], 0.08)
        layer.plot(
            ax=ax,
            facecolor=fill,
            edgecolor=color,
            linewidth=1.5,
            zorder=zorder,
        )
        handles.append(
            Patch(
                facecolor=fill,
                edgecolor=color,
                linewidth=1.5,
                label=f"{distance:g} m impact buffer",
            )
        )
    return handles


# ---------------------------------------------------------------------------
# EJI modules
# ---------------------------------------------------------------------------
def plot_eji_modules(
    gdf: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame,
    scope: str = "LOCAL",
    title: Optional[str] = None,
    output_path: Optional[Path] = None,
    cmap: str = "YlOrRd",
):
    """
    2x2 grid with one map per EJI module (RPL_ percentile ranks).
    scope='LOCAL'    -> ranks relative to the catchment (RPL_<MOD>_LOCAL)
    scope='NATIONAL' -> original EJI ranks relative to the US (RPL_<MOD>)
    Same 0-1 color scale in both, so the two figures are directly comparable.
    """
    suffix = "_LOCAL" if scope.upper() == "LOCAL" else ""
    scope_label = "compared within catchment" if suffix else "compared to the US"

    fig, axes = plt.subplots(2, 2, figsize=(12, 13))
    for ax, (mod, label) in zip(axes.flat, MODULE_LABELS.items()):
        col = f"RPL_{mod}{suffix}"
        ax.set_axis_off()
        if col not in gdf.columns:
            ax.set_title(f"{label}\n({col} missing)", fontsize=11)
            continue

        gdf.plot(
            column=col, ax=ax, cmap=cmap, vmin=0, vmax=1,
            edgecolor="white", linewidth=0.3,
            legend=True,
            legend_kwds={"label": "Percentile rank (0 = lowest, 1 = highest)", "shrink": 0.6},
            missing_kwds={"color": "lightgrey", "hatch": "///", "label": "No data"},
        )
        boundary.boundary.plot(ax=ax, color="black", linewidth=0.8)
        ax.set_title(f"{label}\n{col}", fontsize=11)

    fig.suptitle(title or f"EJI modules ({scope_label})", fontsize=14)
    plt.tight_layout()
    _save(fig, output_path)


# ---------------------------------------------------------------------------
# Land use
# ---------------------------------------------------------------------------
def plot_land_use_overlay(
    tracts: gpd.GeoDataFrame,
    land_use: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame,
    land_use_col: str = "LANDUSE",
    title: Optional[str] = None,
    output_path: Optional[Path] = None,
):
    """Original land use categories (unclassified) on top of the census tracts."""
    col = next((c for c in land_use.columns if c.lower() == land_use_col.lower()), None)
    if col is None:
        logger.error(f"Land use column '{land_use_col}' not found. Columns: {list(land_use.columns)}")
        return

    n_cat = land_use[col].nunique()
    if n_cat > 20:
        logger.warning(f"{n_cat} land use categories: colors will repeat (tab20 has 20).")

    fig, ax = plt.subplots(figsize=(12, 13))
    tracts.plot(ax=ax, color="whitesmoke", edgecolor="none")
    land_use.plot(
        ax=ax, column=col, categorical=True, cmap="tab20",
        linewidth=0, alpha=0.85, legend=True,
        legend_kwds={"loc": "upper left", "bbox_to_anchor": (1.01, 1),
                     "fontsize": 7, "title": "Land use", "frameon": False},
    )
    tracts.boundary.plot(ax=ax, color="dimgrey", linewidth=0.4)
    boundary.boundary.plot(ax=ax, color="black", linewidth=1.2)

    ax.set_title(title or f"Land use and census tracts ({len(tracts)} tracts)", fontsize=13)
    ax.set_axis_off()
    _save(fig, output_path)


def plot_land_use_categories(
    land_use: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame,
    tracts: Optional[gpd.GeoDataFrame] = None,
    class_col: str = "LU_CLASS",
    categories: Optional[List[str]] = None,
    colors: Dict[str, str] = LAND_USE_COLORS,
    title: Optional[str] = None,
    output_path: Optional[Path] = None,
):
    """
    Grouped land use categories with fixed colors.
    categories=None -> all categories
    categories=[...] -> only these are colored; everything else is drawn light grey for context
    Legend shows each category's share of the total parcel area.
    """
    if class_col not in land_use.columns:
        logger.error(f"'{class_col}' not found. Run the land use classification first.")
        return

    areas = land_use.geometry.area
    total_area = areas.sum()
    in_data = set(land_use[class_col])
    if categories is None:
        categories = [c for c in colors if c in in_data] + sorted(in_data - set(colors))

    fig, ax = plt.subplots(figsize=(12, 13))
    handles = []

    if tracts is not None:
        tracts.plot(ax=ax, color="white", edgecolor="none")

    # Non-selected categories as grey background
    rest = land_use[~land_use[class_col].isin(categories)]
    if not rest.empty:
        rest.plot(ax=ax, color=BACKGROUND_COLOR, linewidth=0)

    for cat in categories:
        mask = land_use[class_col] == cat
        if not mask.any():
            logger.warning(f"No parcels in category '{cat}'.")
            continue
        color = colors.get(cat, "#000000")
        land_use[mask].plot(ax=ax, color=color, linewidth=0)
        share = 100 * areas[mask].sum() / total_area
        handles.append(Patch(facecolor=color, label=f"{cat} ({share:.0f}% of parcel area)"))

    if not rest.empty:
        share = 100 * areas[rest.index].sum() / total_area
        handles.append(Patch(facecolor=BACKGROUND_COLOR, edgecolor="lightgrey",
                             label=f"Other land uses ({share:.0f}%)"))

    if tracts is not None:
        tracts.boundary.plot(ax=ax, color="dimgrey", linewidth=0.3)
    boundary.boundary.plot(ax=ax, color="black", linewidth=1.2)

    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1),
              frameon=False, title="Land use", fontsize=9)
    ax.set_title(title or "Land use categories", fontsize=13)
    ax.set_axis_off()
    _save(fig, output_path)


# ---------------------------------------------------------------------------
# Context layers (parks, lakes, streams) on the preprocessing check map
# ---------------------------------------------------------------------------
def plot_context_layers(
    tracts: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame,
    context_layers: Dict[str, gpd.GeoDataFrame],
    land_use: Optional[gpd.GeoDataFrame] = None,
    title: Optional[str] = None,
    output_path: Optional[Path] = None,
):
    """
    Same base as check_preprocessing (grey parcels, tract lines, boundary) with every
    context layer on top. Polygons are filled, lines drawn as lines; styles by layer name.
    """
    fig, ax = plt.subplots(figsize=(10, 12))
    handles = []

    if land_use is not None:
        land_use.plot(ax=ax, color="lightgrey", linewidth=0)
        handles.append(Patch(facecolor="lightgrey", label="Land use parcels"))

    styled = [(name, gdf, _context_style(name, i)) for i, (name, gdf) in enumerate(context_layers.items())]
    for name, gdf, style in sorted(styled, key=lambda x: x[2]["order"]):
        if gdf.empty:
            continue
        geom_types = set(gdf.geom_type)
        if geom_types <= {"LineString", "MultiLineString"}:
            gdf.plot(ax=ax, color=style["color"], linewidth=0.6)
            handles.append(Line2D([0], [0], color=style["color"], lw=1.5, label=style["label"]))
        elif geom_types <= {"Point", "MultiPoint"}:
            gdf.plot(ax=ax, color=style["color"], markersize=8)
            handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor=style["color"],
                                  markersize=6, label=style["label"]))
        else:
            gdf.plot(ax=ax, color=style["color"], alpha=0.8, edgecolor="none")
            handles.append(Patch(facecolor=style["color"], alpha=0.8, label=style["label"]))
        logger.info(f"Context layer '{name}': {len(gdf)} features ({', '.join(sorted(geom_types))})")

    tracts.boundary.plot(ax=ax, color="dimgrey", linewidth=0.4)
    boundary.boundary.plot(ax=ax, color="black", linewidth=1.5)
    handles += [
        Line2D([0], [0], color="dimgrey", lw=0.8, label="Census tracts"),
        Line2D([0], [0], color="black", lw=1.5, label="Catchment boundary"),
    ]

    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9)
    ax.set_title(title or f"Preprocessing check with context layers ({len(tracts)} tracts)", fontsize=13)
    ax.set_axis_off()
    _save(fig, output_path)


# ---------------------------------------------------------------------------
# Land use categories + context layers
# ---------------------------------------------------------------------------
def plot_land_use_with_context(
    land_use: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame,
    context_layers: Dict[str, gpd.GeoDataFrame],
    tracts: Optional[gpd.GeoDataFrame] = None,
    class_col: str = "LU_CLASS",
    categories: Optional[List[str]] = None,
    colors: Dict[str, str] = LAND_USE_COLORS,
    context_alpha: float = 0.9,
    title: Optional[str] = None,
    output_path: Optional[Path] = None,
    data_centers: gpd.GeoDataFrame | None = None,
    impact_buffers: gpd.GeoDataFrame | None = None,
):
    """
    Grouped land use categories with all context layers drawn as filled polygons on top.
    Draw order follows CONTEXT_STYLES: parks first, then lakes, then streams (water stays visible).
    categories=None -> all categories; categories=[...] -> only these colored, rest grey.
    Two legends: land use categories and context layers.
    """
    if class_col not in land_use.columns:
        logger.error(f"'{class_col}' not found. Run the land use classification first.")
        return

    if impact_buffers is not None and not impact_buffers.empty:
        if impact_buffers.crs is None or boundary.crs is None:
            raise ValueError("Impact buffers and study-area boundary must have a CRS.")
        if impact_buffers.crs != boundary.crs:
            impact_buffers = impact_buffers.to_crs(boundary.crs)
    if data_centers is not None:
        if data_centers.crs is None or boundary.crs is None:
            raise ValueError("Data centers and study-area boundary must have a CRS.")
        if data_centers.crs != boundary.crs:
            data_centers = data_centers.to_crs(boundary.crs)
    distances, buffer_colors = _impact_buffer_styles(impact_buffers)
    zoom_centers = data_centers.iloc[0:0] if data_centers is not None else None
    if distances and data_centers is not None and not data_centers.empty:
        if "dc_id" not in data_centers.columns or "dc_id" not in impact_buffers.columns:
            raise ValueError("Data centers and impact buffers must contain a 'dc_id' column.")
        zoom_centers = data_centers[data_centers["dc_id"].isin(impact_buffers["dc_id"])]
    panel_rows = (len(zoom_centers) + 1) // 2 if zoom_centers is not None else 0

    areas = land_use.geometry.area
    total_area = areas.sum()
    in_data = set(land_use[class_col])
    if categories is None:
        categories = [c for c in colors if c in in_data] + sorted(in_data - set(colors))

    if panel_rows:
        figure_height = 13 + 3 * panel_rows
        fig = plt.figure(figsize=(15, figure_height))
        panel_top = (0.45 + panel_rows * 2.5 + (panel_rows - 1) * 0.25) / figure_height
        map_bottom = panel_top + 0.06
        ax = fig.add_axes([0.055, map_bottom, 0.66, 0.9 - map_bottom])
    else:
        fig, ax = plt.subplots(figsize=(15, 13) if distances else (12, 13))
    if distances and not panel_rows:
        fig.subplots_adjust(right=0.73)

    # --- Land use base ---
    if tracts is not None:
        tracts.plot(ax=ax, color="white", edgecolor="none")

    lu_handles = []
    rest = land_use[~land_use[class_col].isin(categories)]
    if not rest.empty:
        rest.plot(ax=ax, color=BACKGROUND_COLOR, linewidth=0)

    for cat in categories:
        mask = land_use[class_col] == cat
        if not mask.any():
            continue
        color = colors.get(cat, "#000000")
        land_use[mask].plot(ax=ax, color=color, linewidth=0)
        share = 100 * areas[mask].sum() / total_area
        lu_handles.append(Patch(facecolor=color, label=f"{cat} ({share:.0f}%)"))

    if not rest.empty:
        share = 100 * areas[rest.index].sum() / total_area
        lu_handles.append(Patch(facecolor=BACKGROUND_COLOR, edgecolor="lightgrey",
                                label=f"Other land uses ({share:.0f}%)"))

    # --- Context layers: filled, drawn in CONTEXT_STYLES order (parks -> lakes -> streams) ---
    styled = [(name, gdf, _context_style(name, i)) for i, (name, gdf) in enumerate(context_layers.items())]
    styled.sort(key=lambda x: x[2]["order"])

    ctx_handles = []
    for name, gdf, style in styled:
        if gdf.empty:
            continue
        geom_types = set(gdf.geom_type)
        color, label = style["color"], style["label"]

        if geom_types <= {"LineString", "MultiLineString"}:
            gdf.plot(ax=ax, color=color, linewidth=0.6)
            ctx_handles.append(Line2D([0], [0], color=color, lw=1.5, label=label))
        elif geom_types <= {"Point", "MultiPoint"}:
            gdf.plot(ax=ax, color=color, markersize=8)
            ctx_handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor=color,
                                      markersize=6, label=label))
        else:
            gdf.plot(ax=ax, color=color, alpha=context_alpha, edgecolor="none")
            ctx_handles.append(Patch(facecolor=color, alpha=context_alpha, label=label))

    # --- Boundaries ---
    if tracts is not None:
        tracts.boundary.plot(ax=ax, color="dimgrey", linewidth=0.3)
    boundary.boundary.plot(ax=ax, color="black", linewidth=1.2)
    ctx_handles.append(Line2D([0], [0], color="black", lw=1.5, label="Catchment boundary"))

    if impact_buffers is not None and distances:
        ctx_handles.extend(_plot_impact_buffers(ax, impact_buffers, distances, buffer_colors, zorder=4))
    if data_centers is not None and not data_centers.empty:
        if "in_study_area" in data_centers.columns:
            inside_flag = data_centers["in_study_area"].astype(bool)
            inside, outside = data_centers[inside_flag], data_centers[~inside_flag]
        else:
            inside, outside = data_centers, data_centers.iloc[0:0]
        if not inside.empty:
            inside.plot(
                ax=ax,
                color="#d7301f",
                markersize=32,
                edgecolor="black",
                linewidth=0.5,
                zorder=5,
            )
            ctx_handles.append(
                Line2D(
                    [0], [0], marker="o", color="w", markerfacecolor="#d7301f",
                    markeredgecolor="black", markersize=7,
                    label=f"Data centers in study area ({len(inside)})",
                )
            )
        if not outside.empty:
            outside.plot(
                ax=ax,
                color="#fdae6b",
                markersize=28,
                edgecolor="black",
                linewidth=0.5,
                zorder=5,
            )
            ctx_handles.append(
                Line2D(
                    [0], [0], marker="o", color="w", markerfacecolor="#fdae6b",
                    markeredgecolor="black", markersize=7,
                    label=f"Data centers nearby ({len(outside)})",
                )
            )

    # --- Two legends ---
    lu_legend = ax.legend(handles=lu_handles, loc="upper left", bbox_to_anchor=(1.01, 1),
                          frameon=False, title="Land use (% of parcel area)", fontsize=9)
    ax.add_artist(lu_legend)
    ax.legend(handles=ctx_handles, loc="lower left", bbox_to_anchor=(1.01, 0),
              frameon=False, title="Context layers", fontsize=9)

    ax.set_title(title or "Land use categories with parks and water features", fontsize=13)
    ax.set_axis_off()

    if panel_rows:
        panel_bottom = 0.45 / figure_height
        panel_height = 2.5 / figure_height
        panel_gap = 0.25 / figure_height

        for index, (_, center) in enumerate(zoom_centers.iterrows()):
            center_buffers = impact_buffers[impact_buffers["dc_id"] == center["dc_id"]]
            if center_buffers.empty:
                continue

            radius = float(center_buffers["buffer_m"].max())
            half_width = radius * 1.4
            x, y = center.geometry.x, center.geometry.y
            minx, maxx = x - half_width, x + half_width
            miny, maxy = y - half_width, y + half_width

            row, column = divmod(index, 2)
            left = 0.055 + column * 0.46
            bottom = panel_bottom + (panel_rows - row - 1) * (panel_height + panel_gap)
            detail_ax = fig.add_axes([left, bottom, 0.43, panel_height])

            nearby_tracts = tracts.cx[minx:maxx, miny:maxy] if tracts is not None else None
            if nearby_tracts is not None and not nearby_tracts.empty:
                nearby_tracts.plot(ax=detail_ax, color="white", edgecolor="none")

            nearby_land_use = land_use.cx[minx:maxx, miny:maxy]
            nearby_rest = nearby_land_use[~nearby_land_use[class_col].isin(categories)]
            if not nearby_rest.empty:
                nearby_rest.plot(ax=detail_ax, color=BACKGROUND_COLOR, linewidth=0)
            for category in categories:
                category_layer = nearby_land_use[nearby_land_use[class_col] == category]
                if not category_layer.empty:
                    category_layer.plot(
                        ax=detail_ax,
                        color=colors.get(category, "#000000"),
                        linewidth=0,
                    )

            for name, context_gdf, style in styled:
                nearby_context = context_gdf.cx[minx:maxx, miny:maxy]
                if nearby_context.empty:
                    continue
                geom_types = set(nearby_context.geom_type)
                if geom_types <= {"LineString", "MultiLineString"}:
                    nearby_context.plot(ax=detail_ax, color=style["color"], linewidth=0.6)
                elif geom_types <= {"Point", "MultiPoint"}:
                    nearby_context.plot(ax=detail_ax, color=style["color"], markersize=8)
                else:
                    nearby_context.plot(
                        ax=detail_ax,
                        color=style["color"],
                        alpha=context_alpha,
                        edgecolor="none",
                    )

            if nearby_tracts is not None and not nearby_tracts.empty:
                nearby_tracts.boundary.plot(ax=detail_ax, color="dimgrey", linewidth=0.3)
            nearby_boundary = boundary.cx[minx:maxx, miny:maxy]
            if not nearby_boundary.empty:
                nearby_boundary.boundary.plot(ax=detail_ax, color="black", linewidth=0.7)

            nearby_buffers = impact_buffers.cx[minx:maxx, miny:maxy]
            for distance in reversed(distances):
                buffer_layer = nearby_buffers[nearby_buffers["buffer_m"] == distance]
                if not buffer_layer.empty:
                    _plot_impact_buffers(
                        detail_ax,
                        buffer_layer,
                        [distance],
                        buffer_colors,
                        zorder=4,
                    )

            nearby_centers = data_centers.cx[minx:maxx, miny:maxy]
            if not nearby_centers.empty:
                if "in_study_area" in nearby_centers.columns:
                    nearby_inside_flag = nearby_centers["in_study_area"].astype(bool)
                    nearby_inside = nearby_centers[nearby_inside_flag]
                    nearby_outside = nearby_centers[~nearby_inside_flag]
                else:
                    nearby_inside = nearby_centers
                    nearby_outside = nearby_centers.iloc[0:0]
                if not nearby_inside.empty:
                    nearby_inside.plot(
                        ax=detail_ax,
                        color="#d7301f",
                        markersize=12,
                        edgecolor="black",
                        linewidth=0.4,
                        zorder=5,
                    )
                if not nearby_outside.empty:
                    nearby_outside.plot(
                        ax=detail_ax,
                        color="#fdae6b",
                        markersize=12,
                        edgecolor="black",
                        linewidth=0.4,
                        zorder=5,
                    )

            name = center.get("facility_name", f"DC {center['dc_id']}")
            name = str(name) if name else f"DC {center['dc_id']}"
            if len(name) > 40:
                name = name[:37] + "..."
            detail_ax.set_title(name, fontsize=9, pad=2)
            detail_ax.set_xlim(minx, maxx)
            detail_ax.set_ylim(miny, maxy)
            detail_ax.set_aspect("equal")
            detail_ax.set_axis_off()

    _save(fig, output_path)


# ---------------------------------------------------------------------------
# Data Center point layer
# ---------------------------------------------------------------------------

def plot_data_centers(
    tracts: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame,
    data_centers: gpd.GeoDataFrame,
    search_buffer_m: float = 0,
    title: Optional[str] = None,
    output_path: Optional[Path] = None,
    impact_buffers: gpd.GeoDataFrame | None = None,
):
    """Plot data-center points, impact buffers, study boundary, and search buffer."""
    has_buffers = impact_buffers is not None and not impact_buffers.empty
    panel_rows = (len(data_centers) + 1) // 2 if has_buffers else 0
    figure_height = max(12, 2.8 * panel_rows + 6) if has_buffers else 12
    fig, ax = plt.subplots(figsize=(15, figure_height) if has_buffers else (10, 12))
    if has_buffers:
        fig.subplots_adjust(right=0.63)

    handles = [Line2D([0], [0], color="black", lw=1.2, label="Study area boundary")]
    if impact_buffers is not None and not impact_buffers.empty:
        missing_columns = {"dc_id", "buffer_m"} - set(impact_buffers.columns)
        if missing_columns:
            raise ValueError(f"Impact-buffer layer is missing columns: {sorted(missing_columns)}")
        if impact_buffers.crs is None or boundary.crs is None:
            raise ValueError("Impact buffers and study-area boundary must have a CRS.")
        if impact_buffers.crs != boundary.crs:
            impact_buffers = impact_buffers.to_crs(boundary.crs)

        distances = sorted(impact_buffers["buffer_m"].dropna().unique())
        colors = {
            distance: plt.cm.viridis(index / max(len(distances) - 1, 1))
            for index, distance in enumerate(distances)
        }
    else:
        distances = []
        colors = {}

    tracts.plot(ax=ax, color="whitesmoke", edgecolor="lightgrey", linewidth=0.3)
    if distances:
        for distance in reversed(distances):
            layer = impact_buffers[impact_buffers["buffer_m"] == distance]
            color = colors[distance]
            layer.plot(
                ax=ax,
                facecolor=(*color[:3], 0.08),
                edgecolor=color,
                linewidth=1.5,
                zorder=2,
            )
            handles.append(
                Patch(
                    facecolor=(*color[:3], 0.08),
                    edgecolor=color,
                    linewidth=1.5,
                    label=f"{distance:g} m impact buffer",
                )
            )

    boundary.boundary.plot(ax=ax, color="black", linewidth=1.2, zorder=3)

    if "in_study_area" in data_centers.columns:
        flag = data_centers["in_study_area"].astype(bool)
        inside, outside = data_centers[flag], data_centers[~flag]
    else:
        inside, outside = data_centers, data_centers.iloc[0:0]

    if not inside.empty:
        inside.plot(ax=ax, color="#d7301f", markersize=40, edgecolor="black", linewidth=0.5, zorder=3)
    handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor="#d7301f", markeredgecolor="black",
                          markersize=8, label=f"Data centers in study area ({len(inside)})"))
    if not outside.empty:
        outside.plot(ax=ax, color="#fdae6b", markersize=30, edgecolor="black", linewidth=0.5, zorder=3)
        handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor="#fdae6b", markeredgecolor="black",
                              markersize=7, label=f"Data centers nearby ({len(outside)})"))

    if search_buffer_m > 0:
        search = boundary.buffer(search_buffer_m)
        search.boundary.plot(ax=ax, color="grey", linewidth=0.8, linestyle="--", zorder=1)
        handles.append(Line2D([0], [0], color="grey", lw=0.8, ls="--",
                              label=f"Search buffer ({search_buffer_m / 1000:g} km)"))
        minx, miny, maxx, maxy = search.total_bounds
        ax.set_xlim(minx, maxx)
        ax.set_ylim(miny, maxy)

    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9)
    ax.set_title(title or "Data center locations", fontsize=13)
    ax.set_axis_off()

    if distances:
        fig.text(0.66, 0.64, "Zoomed view by data center", fontsize=10, weight="bold")
        panel_top = 0.62
        panel_bottom = 0.035
        panel_gap = 0.018
        panel_height = min(
            0.28,
            (panel_top - panel_bottom - panel_gap * (panel_rows - 1)) / panel_rows,
        )

        for index, (_, center) in enumerate(data_centers.iterrows()):
            center_buffers = impact_buffers[impact_buffers["dc_id"] == center["dc_id"]]
            if center_buffers.empty:
                continue

            radius = float(center_buffers["buffer_m"].max())
            half_width = radius * 1.4
            x, y = center.geometry.x, center.geometry.y
            minx, maxx = x - half_width, x + half_width
            miny, maxy = y - half_width, y + half_width
            nearby_tracts = tracts.cx[minx:maxx, miny:maxy]
            nearby_boundary = boundary.cx[minx:maxx, miny:maxy]
            nearby_buffers = impact_buffers.cx[minx:maxx, miny:maxy]
            nearby_centers = data_centers.cx[minx:maxx, miny:maxy]

            column = index % 2
            row = index // 2
            left = 0.66 + column * 0.16
            bottom = panel_top - (row + 1) * panel_height - row * panel_gap
            detail_ax = fig.add_axes([left, bottom, 0.15, panel_height])

            if not nearby_tracts.empty:
                nearby_tracts.plot(
                    ax=detail_ax,
                    color="whitesmoke",
                    edgecolor="lightgrey",
                    linewidth=0.4,
                )
            if not nearby_boundary.empty:
                nearby_boundary.boundary.plot(ax=detail_ax, color="black", linewidth=0.7)
            for distance in reversed(distances):
                layer = nearby_buffers[nearby_buffers["buffer_m"] == distance]
                if not layer.empty:
                    color = colors[distance]
                    layer.plot(
                        ax=detail_ax,
                        facecolor=(*color[:3], 0.08),
                        edgecolor=color,
                        linewidth=1.5,
                    )

            if not nearby_centers.empty:
                if "in_study_area" in nearby_centers.columns:
                    flag = nearby_centers["in_study_area"].astype(bool)
                    inside_centers = nearby_centers[flag]
                    outside_centers = nearby_centers[~flag]
                    if not inside_centers.empty:
                        inside_centers.plot(
                            ax=detail_ax,
                            color="#d7301f",
                            markersize=12,
                            edgecolor="black",
                            linewidth=0.4,
                            zorder=4,
                        )
                    if not outside_centers.empty:
                        outside_centers.plot(
                            ax=detail_ax,
                            color="#fdae6b",
                            markersize=12,
                            edgecolor="black",
                            linewidth=0.4,
                            zorder=4,
                        )
                else:
                    nearby_centers.plot(
                        ax=detail_ax,
                        color="#d7301f",
                        markersize=12,
                        edgecolor="black",
                        linewidth=0.4,
                        zorder=4,
                    )

            name = center.get("facility_name", f"DC {center['dc_id']}")
            name = str(name) if name else f"DC {center['dc_id']}"
            if len(name) > 30:
                name = name[:27] + "..."
            detail_ax.set_title(name, fontsize=8, pad=2)
            detail_ax.set_xlim(minx, maxx)
            detail_ax.set_ylim(miny, maxy)
            detail_ax.set_aspect("equal")
            detail_ax.set_axis_off()

    _save(fig, output_path)


# ---------------------------------------------------------------------------
# SEVI map
# ---------------------------------------------------------------------------

def plot_composite_sevi(
    area_name: str, 
    sevi_dir: Path, 
    dc_dir: Path = None,
    title: Optional[str] = None, 
    output_dir: Path = Path("outputs/maps"),
    impact_buffers: gpd.GeoDataFrame | None = None,
    output_path: Path | None = None,
):
    """Creates a continuous choropleth map of the Composite SEVI (0-1)."""
    sevi_path = sevi_dir / f"composite_sevi_{area_name}.geojson"
    if not sevi_path.exists():
        logger.error(f"Composite SEVI file not found: {sevi_path}")
        return

    gdf = gpd.read_file(sevi_path)

    if impact_buffers is not None and not impact_buffers.empty:
        if impact_buffers.crs is None or gdf.crs is None:
            raise ValueError("Impact buffers and Composite SEVI layer must have a CRS.")
        if impact_buffers.crs != gdf.crs:
            impact_buffers = impact_buffers.to_crs(gdf.crs)
    distances, buffer_colors = _impact_buffer_styles(impact_buffers)

    # 2. Setup Plot
    fig, ax = plt.subplots(1, 1, figsize=(15, 10) if distances else (12, 10))
    if distances:
        fig.subplots_adjust(right=0.73)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 3. Plot Choropleth
    # 'YlOrRd' (Yellow-Orange-Red) is standard for vulnerability/risk maps
    gdf.plot(
        column="composite_sevi",
        cmap="YlOrRd",
        legend=True,
        legend_kwds={"label": "Composite SEVI Score (0=Low, 1=High)"},
        ax=ax, edgecolor="white", linewidth=0.5
    )

    legend_handles = []
    if impact_buffers is not None and distances:
        legend_handles.extend(_plot_impact_buffers(ax, impact_buffers, distances, buffer_colors, zorder=4))

    # 4. Overlay data centers, if provided.
    if dc_dir:
        dc_path = dc_dir / f"data_centers_{area_name}.geojson"
        if dc_path.exists():
            dcs = gpd.read_file(dc_path)
            if dcs.crs is None or gdf.crs is None:
                raise ValueError("Data centers and Composite SEVI layer must have a CRS.")
            if dcs.crs != gdf.crs:
                dcs = dcs.to_crs(gdf.crs)
            dcs.plot(
                ax=ax, 
                color="blue", 
                marker="^", 
                markersize=100, 
                edgecolor="black",
                zorder=5
            )
            legend_handles.append(
                Line2D(
                    [0], [0], marker="^", color="w", markerfacecolor="blue",
                    markeredgecolor="black", markersize=8, label="Data center",
                )
            )
        else:
            logger.warning("DC file not found, skipping overlay.")

    if legend_handles:
        ax.legend(handles=legend_handles, loc="upper right", fontsize=9)

    # 5. Final Formatting
    ax.set_title(title, fontsize=15)
    ax.set_axis_off()

    save_path = output_path or output_dir / f"composite_sevi_{area_name}.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    logger.info("Composite SEVI map saved to %s", save_path)


## Map with categories

def plot_risk_categories(
    area_name: str, 
    sevi_dir: Path, 
    dc_dir: Path = None, 
    title: Optional[str] = None,
    output_dir: Path = Path("outputs/maps")
):
    """Creates a discrete 3-color map (Green, Yellow, Red) based on Risk Level."""
    sevi_path = sevi_dir / f"composite_sevi_{area_name}.geojson"
    if not sevi_path.exists():
        logger.error(f"Composite SEVI file not found: {sevi_path}")
        return

    gdf = gpd.read_file(sevi_path)
    risk_colors = {
        "Very Low Risk": "#B2DF87",       # Light Green
        "Low-Moderate Risk": "#FEE08B",   # Yellow
        "Moderate-High Risk": "#FB9A99",  # Light Red/Pink
        "High Risk": "#D73027"           # Deep Red
    }

    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    output_dir.mkdir(parents=True, exist_ok=True)

    for risk, color in risk_colors.items():
        gdf[gdf["risk_level"] == risk].plot(
            ax=ax, color=color, edgecolor="white", linewidth=0.5, label=risk
        )

    if dc_dir:
        dc_path = dc_dir / f"data_centers_{area_name}.geojson"
        if dc_path.exists():
            gpd.read_file(dc_path).plot(ax=ax, color="blue", marker="^", markersize=100, zorder=5)

    ax.set_title(title, fontsize=15)
    ax.legend(
        title="Vulnerability Level", 
        loc='center right', 
        bbox_to_anchor=(-0.05, 0.5), # -0.05 = just outside left edge, 0.5 = centered vertically
        fontsize=12
    )
    ax.set_axis_off()
    plt.savefig(output_dir / f"sevi_risk_categories_{area_name}.png", bbox_inches="tight", dpi=300)
    plt.close()

    logger.info(f"Saved Composite SEVI map to {output_dir}")


# LISA MAPS

def plot_lisa_results(
    area_name: str, 
    spatial_dir: Path, 
    boundary_path: Path, 
    title: str, # Pass the base title here
    output_dir: Path = Path("visualizations")
):
    """
    Creates two outputs:
    1. A 2x2 grid of the 4 individual EJI module LISA maps.
    2. A high-resolution standalone map of the Composite SEVI LISA hotspots.
    """
    lisa_colors = {
        "HH": "#d73027", "LL": "#4575b4", "HL": "#fee090", "LH": "#abd9e9", "NS": "#f7f7f7"
    }

    # --- PART 1: 2x2 Grid for EJI Modules ---
    modules = ["RPL_SVM_LOCAL", "RPL_EBM_LOCAL", "RPL_HVM_LOCAL", "RPL_CBM_LOCAL"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    boundary = gpd.read_file(boundary_path)

    for i, module in enumerate(modules):
        ax = axes[i]
        file_path = spatial_dir / f"lisa_hotspots_{module}_{area_name}.geojson"
        if not file_path.exists():
            ax.text(0.5, 0.5, f"Missing: {module}", ha='center')
            ax.axis('off')
            continue
            
        gdf = gpd.read_file(file_path)
        boundary.plot(ax=ax, color='none', edgecolor='black', linewidth=0.5)
        gdf.boundary.plot(ax=ax, color='#808080', linewidth=0.4)
        gdf.plot(
            ax=ax, categorical=True, legend=False, 
            color=[lisa_colors.get(val, "#f7f7f7") for val in gdf["lisa_cluster"]]
        )
        ax.set_title(f"{module.replace('RPL_', '').replace('_LOCAL', '')}", fontsize=14, fontweight='bold')
        ax.axis('off')

    legend_elements = [Line2D([0], [0], marker='s', color='w', label=k, 
                              markerfacecolor=v, markersize=15) for k, v in lisa_colors.items()]
    fig.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, 0.05), 
               ncol=5, title="LISA Clusters", fontsize=12)

    # Use the base title + a suffix
    plt.suptitle(f"{title} - Module Grid", fontsize=20, fontweight='bold')
    plt.tight_layout(rect=[0, 0.1, 1, 0.95])
    grid_path = output_dir / f"lisa_module_grid_{area_name}.png"
    plt.savefig(grid_path, dpi=300)
    plt.close()

    # --- PART 2: Standalone Composite SEVI Map ---
    plt.figure(figsize=(10, 10))
    ax = plt.gca()
    
    comp_path = spatial_dir / f"lisa_hotspots_composite_sevi_{area_name}.geojson"
    if comp_path.exists():
        gdf_comp = gpd.read_file(comp_path)
        boundary.plot(ax=ax, color='none', edgecolor='black', linewidth=0.7)
        gdf_comp.boundary.plot(ax=ax, color='#808080', linewidth=0.6)
        gdf_comp.plot(
            ax=ax, categorical=True, legend=False, 
            color=[lisa_colors.get(val, "#f7f7f7") for val in gdf_comp["lisa_cluster"]]
        )
        
        # Use the base title + a suffix
        plt.title(f"{title} - Composite SEVI", fontsize=18, fontweight='bold')
        
        legend_elements = [Line2D([0], [0], marker='s', color='w', label=k, 
                                  markerfacecolor=v, markersize=15) for k, v in lisa_colors.items()]
        ax.legend(
            handles=legend_elements, 
            loc='lower left', 
            bbox_to_anchor=(1.05, 0), 
            title="LISA Clusters",
            fontsize=12
        )
        ax.axis('off')
        
        standalone_path = output_dir / f"lisa_composite_standalone_{area_name}.png"
        plt.savefig(standalone_path, dpi=300, bbox_inches='tight')
        plt.close()