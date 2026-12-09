
## Interactive map prototype

The Streamlit interface uses Folium (which renders a Leaflet map) to display
Composite SEVI tracts by their four risk levels, data-center locations, and
impact buffers. The map legend shows the Composite SEVI risk levels and
land-use categories only while their corresponding layers are enabled.
Hovering over a tract or land-use feature shows its attributes. The app reads
prepared GeoJSON and CSV files from `data/cleaned/`; run the analysis pipeline
first if those outputs are missing. State and County are searchable dropdowns
based on generated study areas. Click a data-center point to show its details
and 300 m land-use summary in the sidebar. The land-use context overlay is
simplified and grouped by category for display.

```powershell
uv run dc_impacts
uv run streamlit run src\dc_impacts\ui.py
```

The map uses OpenStreetMap as its standard, non-satellite basemap. Additional
non-spatial impacts and policy information are not yet integrated into the
prototype.
