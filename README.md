# GIS-Based Tool to Understand Data Center Impacts on Community
Thesis Project by Kana Tateishi, "Contributing to Community Knowledge on Potential Data Center Impacts Using Spatial Decision Support Systems: A New York Case Study"

## Project Structure

```
dc_impacts/
├── data/
│   ├── raw/                                 # untouched downloads
|   |   ├── context/                         # additional data for spatial context - all shapefiles
|   |   ├── Data_Center_Information/         # csv files - point location data
|   |   ├── EJI_2024_United_States.gdb/      # geodatabase file, county geometry is taken from this
|   |   └── Rockland_Land_Use_2021/          # land use data - shapefiles
│   ├── transformed/                         # geometric operations only, transforms to geojson files
|   |   └── context/
│   └── cleaned/                             # attribute cleaning
│       ├── SEVI/                            # Reconfigured layer for SEVI
│       ├── overlays/                        # Reconfigured layer for land use and data center buffer overlays
│       └── spatial_analysis/                # correlation analyses and LISA results
├── src/dc_impacts/
│   ├── __init__.py
│   ├── __main__.py           
│   ├── api.py                                # HTTP API that runs the analysis pipeline
│   ├── a_preprocessing.py                   # filter and clip study area + reproject geometry + geojson
│   ├── b_sevi.py                            # clean/normalize EJI SEVI attributes   
│   ├── c_overlays.py                        # clean data center + land use attributes   
│   ├── d_apply_weights.py 	                 # MCDA weighting + aggregation
│   ├── e_spatial_analysis.py                # Moran's I / LISA on the individual indices and overall composite index
│   ├── f_dc_buffers.py                      # build data center impact buffers
│   ├── g_land_use.py                        # land use percentage inside the buffer
│   └── visualization.py   
├── app/
│   └── index.html                           # Leaflet frontend
├── visualizations/    
│   ├── eji_modules/                         # descriptive, visualize all 4 modules
│   ├── land_use/                            # descriptive, visualize land use layer
│   ├── spatial_analysis_viz/                # LISA hotspot maps
│   └── sevi_map/   		    
├── scripts/
│   └── check_outputs.py   
├── pyproject.toml
└── README.md

```

## Rockland land-use groups

The Rockland land-use crosswalk separates **Secondary Areas** (Office,
Institutional, Regional Commercial), **Third Spaces** (LocalPark - Open Space,
Private Recreation, Local Neighborhood, General Business - Community
Commercial), and **Greenery** (Agricultural and Public Park - Open Space).
Regional Commercial is a generalized source-data label; the county metadata
describes the layer as assessment-based generalized land use but does not define
that label further. In planning terminology it usually refers to commercial
uses serving a broader trade area than a neighborhood-serving use, so the
project keeps the source label and groups it under Secondary Areas.

## Interactive web app

The standalone Leaflet frontend is served by a FastAPI backend. Select a state
and county to run the existing Python/Typer analysis pipeline; the backend
returns the generated SEVI, composite LISA, data-center, and impact-buffer
layers. The composite LISA hotspot layer is available when spatial analysis
produces it and includes a cluster legend. Land use is included when the
pipeline produces it and omitted when that county has no land-use dataset. The
interface exposes the pipeline's land-use source. A land-use file picker is
included as a placeholder, but selected files are not uploaded, categorized, or
used yet. Analysis options appear in an initial dialog and are available again
from the sidebar's **Change Study Area** button after a run. Buffer distances
are entered as comma-separated whole numbers (up to five unique values,
1–10,000 m); spatial weights and the four MCDA weights are also grouped under
**Adjust weights**. The left-panel land-use shares use the largest buffer
distance selected for that analysis.
The sidebar then remains available for selected data-center details, including
MW, status, size rank, facility/property size, building and generator counts,
power source, and cooling information. Blank fields and fields marked **Not
recorded** are omitted from each selected center's details. The **Simulate
Different Scenarios!** button appears below
**Change Study Area** and is enabled after selecting a data-center point. It
opens a modal with size-rank choices only; scenario analysis is not implemented
yet, so **Run analysis** remains disabled. The collapsed **Impacts**, **Relevant
Policy**, and **Community Advocacy** placeholder sections appear after a
data-center point is selected. Saved image visualizations are skipped for web
requests; the interactive map is still displayed.

```powershell
uv sync
uv run dc_impacts_web
```

Open `http://127.0.0.1:8000`. The app needs the source datasets under
`data/raw/`. For a hosted deployment, launch the ASGI app with
`uv run uvicorn dc_impacts.api:app --host 0.0.0.0 --port 8000` and ensure the
host has access to those datasets and writable `data/transformed/` and
`data/cleaned/` directories.
