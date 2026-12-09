"""Streamlit and Folium prototype for exploring the prepared impact layers."""

import html
import math
from pathlib import Path

import geopandas as gpd
import pandas as pd
import streamlit as st
import folium
from branca.element import Element, MacroElement, Template
from shapely.geometry import Point
from streamlit_folium import st_folium


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SEVI_DIR = PROJECT_ROOT / "data" / "cleaned" / "SEVI"
OVERLAYS_DIR = PROJECT_ROOT / "data" / "cleaned" / "overlays"
BUFFER_PALETTE = ("#440154", "#21918c", "#fde725", "#e66101", "#d73027")
RISK_LEVEL_COLORS = {
    "Very Low Risk": "#B2DF87",
    "Low-Moderate Risk": "#FEE08B",
    "Moderate-High Risk": "#FB9A99",
    "High Risk": "#D73027",
}
NO_RISK_COLOR = "#bdbdbd"


class _LayerLegendController(MacroElement):
    _template = Template(
        """
        {% macro script(this, kwargs) %}
        var legendMap = {{ this._parent.get_name() }};
        var seviLayer = {{ this.sevi_layer.get_name() }};
        var landUseLayer = {{ this.land_use_layer.get_name() if this.land_use_layer else 'null' }};
        var mapLegend = document.getElementById("map-legend");
        var seviLegend = document.getElementById("sevi-legend");
        var landUseLegend = document.getElementById("land-use-legend");
        function updateMapLegend() {
            var seviActive = legendMap.hasLayer(seviLayer);
            var landUseActive = landUseLayer !== null && legendMap.hasLayer(landUseLayer);
            seviLegend.style.display = seviActive ? "block" : "none";
            if (landUseLegend) {
                landUseLegend.style.display = landUseActive ? "block" : "none";
            }
            mapLegend.style.display = (seviActive || landUseActive) ? "block" : "none";
        }
        updateMapLegend();
        legendMap.on("overlayadd", updateMapLegend);
        legendMap.on("overlayremove", updateMapLegend);
        {% endmacro %}
        """
    )

    def __init__(
        self,
        sevi_layer: folium.GeoJson,
        land_use_layer: folium.GeoJson | None,
    ) -> None:
        super().__init__()
        self._name = "LayerLegendController"
        self.sevi_layer = sevi_layer
        self.land_use_layer = land_use_layer
LAND_USE_COLORS = {
    "Residential": "#f2c14e",
    "Secondary Areas and Third Spaces": "#e66101",
    "Industrial": "#7b3294",
    "Transportation": "#8c8c8c",
    "Agriculture": "#a6d96a",
    "Other": "#e3e3e3",
    "Unclassified": "#ff00ff",
}


@st.cache_data(show_spinner=False)
def _read_geojson(path: str, modified_ns: int) -> gpd.GeoDataFrame:
    """Read and cache a vector layer, invalidating the cache when its file changes."""
    layer = gpd.read_file(path)
    if layer.crs is None:
        raise ValueError(f"Map layer has no CRS: {path}")
    return layer.to_crs("EPSG:4326")


@st.cache_data(show_spinner=False)
def _read_csv(path: str, modified_ns: int) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def _read_land_use(path: str, modified_ns: int) -> gpd.GeoDataFrame:
    layer = gpd.read_file(path)
    if layer.crs is None:
        raise ValueError(f"Land-use layer has no CRS: {path}")
    if "LU_CLASS" not in layer.columns:
        raise ValueError(f"Land-use layer is missing 'LU_CLASS': {path}")
    geometry_name = layer.geometry.name
    layer = layer[["LU_CLASS", geometry_name]].dropna(subset=["LU_CLASS"])
    layer = layer.dissolve(by="LU_CLASS", as_index=False)
    layer[geometry_name] = layer.geometry.simplify(5, preserve_topology=True)
    return layer.to_crs("EPSG:4326")


def _load_geojson(path: Path) -> gpd.GeoDataFrame:
    return _read_geojson(str(path), path.stat().st_mtime_ns)


def _load_csv(path: Path) -> pd.DataFrame:
    return _read_csv(str(path), path.stat().st_mtime_ns)


def _load_land_use(path: Path) -> gpd.GeoDataFrame:
    return _read_land_use(str(path), path.stat().st_mtime_ns)


def _available_study_areas() -> list[dict[str, str]]:
    areas = []
    for path in sorted(SEVI_DIR.glob("composite_sevi_*.geojson")):
        area_name = path.stem.removeprefix("composite_sevi_")
        layer = _load_geojson(path)
        required = {"COUNTY", "STATEDESC"}
        missing = required - set(layer.columns)
        if missing:
            raise ValueError(
                f"Composite SEVI layer {path.name} is missing location fields: "
                f"{sorted(missing)}"
            )
        states = sorted(layer["STATEDESC"].dropna().astype(str).unique())
        counties = sorted(layer["COUNTY"].dropna().astype(str).unique())
        if states and counties:
            areas.append(
                {
                    "area_name": area_name,
                    "state": " + ".join(states),
                    "county": " + ".join(counties),
                }
            )
    return areas


def _to_web_crs(layer: gpd.GeoDataFrame, label: str) -> gpd.GeoDataFrame:
    if layer.crs is None:
        raise ValueError(f"{label} layer has no CRS.")
    if layer.crs.to_epsg() != 4326:
        return layer.to_crs("EPSG:4326")
    return layer


def _display_value(value) -> str:
    if value is None or pd.isna(value):
        return "Not recorded"
    return str(value)


def _format_percent(value) -> str:
    if value is None or pd.isna(value):
        return "Not available"
    return f"{float(value):.2f}%"


def _buffer_land_use_300m(
    buffer_summary: pd.DataFrame | None,
    center_id,
) -> pd.Series | None:
    if buffer_summary is None or buffer_summary.empty:
        return None
    required = {
        "dc_id",
        "buffer_m",
        "residential_pct",
        "secondary_third_spaces_pct",
    }
    missing = required - set(buffer_summary.columns)
    if missing:
        raise ValueError(f"Buffer summary is missing columns: {sorted(missing)}")
    site_rows = buffer_summary[
        (buffer_summary["dc_id"].astype(str) == str(center_id))
        & (pd.to_numeric(buffer_summary["buffer_m"], errors="coerce") == 300)
    ]
    return None if site_rows.empty else site_rows.iloc[0]


def _clicked_center_id(map_result: dict, data_centers: gpd.GeoDataFrame):
    if not map_result or data_centers.empty:
        return None

    clicked_tooltip = str(map_result.get("last_object_clicked_tooltip") or "")
    for _, center in data_centers.iterrows():
        if f"[ID: {center['dc_id']}]" in clicked_tooltip:
            return center["dc_id"]

    clicked = map_result.get("last_object_clicked")
    if not isinstance(clicked, dict) or clicked.get("lat") is None or clicked.get("lng") is None:
        return None
    if data_centers.crs is None:
        raise ValueError("Data-center layer has no CRS.")

    latitude = float(clicked["lat"])
    click_point = gpd.GeoSeries(
        [Point(float(clicked["lng"]), latitude)],
        crs="EPSG:4326",
    ).to_crs("EPSG:3857").iloc[0]
    projected_centers = data_centers.to_crs("EPSG:3857")
    distances = projected_centers.geometry.distance(click_point)
    nearest_index = distances.idxmin()
    zoom = map_result.get("zoom") or 10
    meters_per_pixel = 156543.03392 * math.cos(math.radians(latitude)) / (2 ** float(zoom))
    if distances.loc[nearest_index] <= max(20, 8 * meters_per_pixel):
        return data_centers.loc[nearest_index, "dc_id"]
    return None


def _render_site_details(
    selected_center_id,
    data_centers: gpd.GeoDataFrame,
    buffer_summary: pd.DataFrame | None,
) -> None:
    st.sidebar.divider()
    st.sidebar.subheader("Selected data center")
    if selected_center_id is None:
        st.sidebar.info("Click a data-center point on the map to see its details here.")
        return

    matches = data_centers[data_centers["dc_id"].astype(str) == str(selected_center_id)]
    if matches.empty:
        st.sidebar.warning("The selected data center is not available in this study area.")
        return

    center = matches.iloc[0]
    st.sidebar.markdown(f"**{_display_value(center.get('facility_name'))}**")
    for label, field in (
        ("Status", "status"),
        ("Operator", "operator_name"),
        ("Purpose", "purpose"),
        ("Capacity (MW)", "mw"),
        ("Expected online", "expected_date_online"),
        ("Power source", "power_source"),
        ("Cooling", "cooling_type"),
        ("Community response", "community_pushback"),
    ):
        st.sidebar.text(f"{label}: {_display_value(center.get(field))}")

    st.sidebar.markdown("**Land use within 300 m**")
    land_use_row = _buffer_land_use_300m(buffer_summary, center["dc_id"])
    st.sidebar.text(
        "Residential: "
        + _format_percent(land_use_row.get("residential_pct") if land_use_row is not None else None)
    )
    st.sidebar.text(
        "Secondary/third spaces: "
        + _format_percent(
            land_use_row.get("secondary_third_spaces_pct")
            if land_use_row is not None else None
        )
    )
    st.sidebar.caption(
        "Electricity rates, air quality, jobs, and legislation are not yet integrated."
    )


def build_folium_map(
    sevi: gpd.GeoDataFrame,
    data_centers: gpd.GeoDataFrame,
    impact_buffers: gpd.GeoDataFrame,
    land_use: gpd.GeoDataFrame | None = None,
) -> folium.Map:
    """Build the interactive Leaflet map using WGS84 GeoJSON layers."""
    sevi = _to_web_crs(sevi, "Composite SEVI")
    data_centers = _to_web_crs(data_centers, "Data centers")
    impact_buffers = _to_web_crs(impact_buffers, "Impact buffers")
    if land_use is not None:
        land_use = _to_web_crs(land_use, "Land use")
    if sevi.empty:
        raise ValueError("The Composite SEVI layer is empty.")
    required_sevi_fields = {"composite_sevi", "risk_level"}
    missing_sevi_fields = required_sevi_fields - set(sevi.columns)
    if missing_sevi_fields:
        raise ValueError(
            f"Composite SEVI layer is missing fields: {sorted(missing_sevi_fields)}."
        )

    minx, miny, maxx, maxy = sevi.total_bounds
    map_view = folium.Map(
        location=((miny + maxy) / 2, (minx + maxx) / 2),
        zoom_start=10,
        tiles=None,
        control_scale=True,
    )
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="Street map",
        overlay=False,
        show=True,
    ).add_to(map_view)

    folium.map.CustomPane(
        "landUsePane",
        z_index=450,
        pointer_events=True,
    ).add_to(map_view)
    folium.map.CustomPane(
        "impactBufferPane",
        z_index=625,
        pointer_events=True,
    ).add_to(map_view)
    folium.map.CustomPane(
        "dataCenterPane",
        z_index=650,
        pointer_events=True,
    ).add_to(map_view)

    tooltip_fields = [
        field for field in ("GEOID", "composite_sevi", "risk_level")
        if field in sevi.columns
    ]
    tooltip_aliases = {
        "GEOID": "Census tract",
        "composite_sevi": "Composite SEVI",
        "risk_level": "Risk category",
    }
    if not data_centers.empty:
        if "dc_id" not in data_centers.columns:
            raise ValueError("Data-center layer is missing 'dc_id'.")
        center_group = folium.FeatureGroup(name="Data-center locations", show=True)
        for _, center in data_centers.iterrows():
            center_id = center["dc_id"]
            name = html.escape(_display_value(center.get("facility_name")))
            marker_label = f"{name} [ID: {center_id}]"
            folium.CircleMarker(
                location=(center.geometry.y, center.geometry.x),
                radius=6,
                color="#7f0000",
                weight=1,
                fill=True,
                fill_color="#d7301f",
                fill_opacity=0.95,
                pane="dataCenterPane",
                tooltip=folium.Tooltip(marker_label, sticky=True, direction="top"),
            ).add_to(center_group)
        center_group.add_to(map_view)

    if not impact_buffers.empty:
        if "buffer_m" not in impact_buffers.columns:
            raise ValueError("Impact-buffer layer is missing 'buffer_m'.")
        distances = sorted(impact_buffers["buffer_m"].dropna().unique())
        colors = {
            distance: BUFFER_PALETTE[index % len(BUFFER_PALETTE)]
            for index, distance in enumerate(distances)
        }
        buffer_tooltip_fields = [
            field for field in ("facility_name", "buffer_m", "status")
            if field in impact_buffers.columns
        ]
        buffer_tooltip_aliases = {
            "facility_name": "Data center",
            "buffer_m": "Buffer radius (m)",
            "status": "Status",
        }
        for distance in distances:
            layer = impact_buffers[impact_buffers["buffer_m"] == distance]
            color = colors[distance]
            folium.GeoJson(
                data=layer.__geo_interface__,
                name=f"{distance:g} m impact buffers",
                pane="impactBufferPane",
                style_function=lambda _, layer_color=color: {
                    "color": layer_color,
                    "weight": 2,
                    "fillColor": layer_color,
                    "fillOpacity": 0.08,
                },
                tooltip=folium.GeoJsonTooltip(
                    fields=buffer_tooltip_fields,
                    aliases=[buffer_tooltip_aliases[field] for field in buffer_tooltip_fields],
                    sticky=False,
                ),
            ).add_to(map_view)

    sevi_layer = folium.GeoJson(
        data=sevi.__geo_interface__,
        name="Composite SEVI (risk level)",
        show=True,
        style_function=lambda feature: {
            "fillColor": (
                RISK_LEVEL_COLORS.get(
                    feature["properties"].get("risk_level"),
                    NO_RISK_COLOR,
                )
            ),
            "color": "#555555",
            "weight": 0.5,
            "fillOpacity": 0.62,
        },
        highlight_function=lambda _: {"weight": 2, "color": "#111111"},
        tooltip=folium.GeoJsonTooltip(
            fields=tooltip_fields,
            aliases=[tooltip_aliases[field] for field in tooltip_fields],
            sticky=False,
        ),
    )
    sevi_layer.add_to(map_view)

    risk_legend_items = "".join(
        (
            '<div style="display:flex;align-items:center;margin-top:4px;">'
            f'<span style="display:inline-block;width:14px;height:14px;'
            f'background:{color};border:1px solid #777;margin-right:7px;"></span>'
            f"{html.escape(label)}</div>"
        )
        for label, color in RISK_LEVEL_COLORS.items()
    )
    risk_legend_items += (
        '<div style="display:flex;align-items:center;margin-top:4px;">'
        f'<span style="display:inline-block;width:14px;height:14px;'
        f'background:{NO_RISK_COLOR};border:1px solid #777;margin-right:7px;"></span>'
        "No data</div>"
    )
    land_use_layer = None
    if land_use is not None and not land_use.empty:
        if "LU_CLASS" not in land_use.columns:
            raise ValueError("Land-use layer is missing 'LU_CLASS'.")
        land_use_layer = folium.GeoJson(
            data=land_use.__geo_interface__,
            name="Land use context",
            show=False,
            pane="landUsePane",
            style_function=lambda feature: {
                "fillColor": LAND_USE_COLORS.get(
                    feature["properties"].get("LU_CLASS"),
                    NO_RISK_COLOR,
                ),
                "color": "#666666",
                "weight": 0.4,
                "fillOpacity": 0.55,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=["LU_CLASS"],
                aliases=["Land-use category"],
                sticky=False,
            ),
        )
        land_use_layer.add_to(map_view)
    legend_html = (
            '<div id="map-legend" style="position:fixed;display:none;bottom:42px;left:10px;z-index:9999;'
        'background:rgba(255,255,255,0.95);padding:9px 11px;'
        'border:1px solid #999;border-radius:4px;'
        'box-shadow:0 1px 5px rgba(0,0,0,0.35);font-size:12px;color:#111;">'
            '<div id="sevi-legend" style="display:none;">'
            '<div style="font-weight:600;">Composite SEVI risk level</div>'
            f"{risk_legend_items}</div>"
    )
    if land_use_layer is not None:
        land_use_legend_items = "".join(
            (
                '<div style="display:flex;align-items:center;margin-top:4px;">'
                f'<span style="display:inline-block;width:14px;height:14px;'
                f'background:{color};border:1px solid #777;margin-right:7px;"></span>'
                f"{html.escape(label)}</div>"
            )
            for label, color in LAND_USE_COLORS.items()
        )
        legend_html += (
            '<div id="land-use-legend" style="display:none;margin-top:8px;'
            'padding-top:6px;border-top:1px solid #bbb;">'
            '<div style="font-weight:600;">Land use context</div>'
            f"{land_use_legend_items}</div>"
        )
    legend_html += "</div>"
    map_view.get_root().html.add_child(Element(legend_html))

    map_view.fit_bounds([[miny, minx], [maxy, maxx]])
    folium.LayerControl(collapsed=False).add_to(map_view)
    _LayerLegendController(sevi_layer, land_use_layer).add_to(map_view)
    return map_view


def main() -> None:
    st.set_page_config(page_title="Data Center Impacts", layout="wide")
    st.title("Data Center Impacts")
    st.caption(
        "Community decision-support map for social-environmental vulnerability "
        "and data-center impact buffers."
    )

    available_areas = _available_study_areas()
    if not available_areas:
        st.warning(
            f"No Composite SEVI layers found in {SEVI_DIR}. "
            "Run the analysis pipeline before launching the map."
        )
        st.stop()

    state_to_counties = {}
    county_to_area = {}
    for area in available_areas:
        state_to_counties.setdefault(area["state"], set()).add(area["county"])
        county_to_area[(area["state"], area["county"])] = area["area_name"]

    states = sorted(state_to_counties)
    selected_state = st.sidebar.selectbox("State", states)
    st.sidebar.caption("Type to search the available options.")
    counties = sorted(state_to_counties[selected_state])
    selected_county = st.sidebar.selectbox("County", counties)
    area_name = county_to_area[(selected_state, selected_county)]

    sevi_path = SEVI_DIR / f"composite_sevi_{area_name}.geojson"
    centers_path = OVERLAYS_DIR / f"data_centers_{area_name}.geojson"
    buffers_path = OVERLAYS_DIR / f"impact_buffers_{area_name}.geojson"
    land_use_path = OVERLAYS_DIR / f"land_use_classified_{area_name}.geojson"
    summary_path = OVERLAYS_DIR / f"buffer_land_use_summary_{area_name}.csv"
    if not sevi_path.exists():
        st.error(f"Required Composite SEVI layer is missing: {sevi_path}")
        st.stop()

    sevi = _load_geojson(sevi_path)
    if centers_path.exists():
        data_centers = _load_geojson(centers_path)
    else:
        st.sidebar.warning("Data-center locations are unavailable for this area.")
        data_centers = gpd.GeoDataFrame(
            {"dc_id": pd.Series(dtype="int64")},
            geometry=gpd.GeoSeries([], crs="EPSG:4326"),
            crs="EPSG:4326",
        )
    if buffers_path.exists():
        impact_buffers = _load_geojson(buffers_path)
    else:
        st.sidebar.warning("Impact buffers are unavailable. Run the pipeline first.")
        impact_buffers = gpd.GeoDataFrame(
            geometry=gpd.GeoSeries([], crs="EPSG:4326"),
            crs="EPSG:4326",
        )

    if land_use_path.exists():
        with st.spinner("Preparing land-use context layer..."):
            land_use = _load_land_use(land_use_path)
    else:
        st.sidebar.warning("Land-use context is unavailable for this area.")
        land_use = None

    buffer_summary = _load_csv(summary_path) if summary_path.exists() else None
    map_view = build_folium_map(
        sevi,
        data_centers,
        impact_buffers,
        land_use=land_use,
    )
    st.caption("Click a data-center point to view its details in the left panel.")
    map_result = st_folium(
        map_view,
        key=f"impact_map_active_legends_{area_name}",
        height=720,
        use_container_width=True,
        returned_objects=["last_object_clicked", "last_object_clicked_tooltip"],
    )
    selected_center_id_key = f"selected_center_id_{area_name}"
    clicked_center_id = _clicked_center_id(map_result, data_centers)
    if clicked_center_id is not None:
        st.session_state[selected_center_id_key] = clicked_center_id
    _render_site_details(
        st.session_state.get(selected_center_id_key),
        data_centers,
        buffer_summary,
    )


if __name__ == "__main__":
    main()
