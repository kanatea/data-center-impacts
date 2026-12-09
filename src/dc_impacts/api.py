"""HTTP API and static frontend for running the impact-analysis pipeline."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal

import geopandas as gpd
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, model_validator

from dc_impacts.__main__ import (
    DC_SEARCH_BUFFER_M,
    EJI_FILENAME,
    LAND_USE_DEFAULT,
)
from dc_impacts.a_preprocessing import (
    COUNTY_COL,
    STATE_ABBR_COL,
    STATE_NAME_COL,
    find_gdb,
    find_vector_files,
    load_county_lookup,
    resolve_county,
)

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
EJI_GDB = RAW_DIR / EJI_FILENAME
APP_DIR = PROJECT_ROOT / "app"
SEVI_DIR = PROJECT_ROOT / "data" / "cleaned" / "SEVI"
OVERLAYS_DIR = PROJECT_ROOT / "data" / "cleaned" / "overlays"
SPATIAL_DIR = PROJECT_ROOT / "data" / "cleaned" / "spatial_analysis"
TRANSFORMED_DIR = PROJECT_ROOT / "data" / "transformed"

app = FastAPI(title="Data Center Impacts API")
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="impact-pipeline")
_jobs: dict[str, AnalysisJob] = {}
_jobs_lock = threading.Lock()
_MAX_QUEUED_JOBS = 5


class AnalysisRequest(BaseModel):
    state: str = Field(min_length=1, max_length=100)
    county: str = Field(min_length=1, max_length=100)
    land_use_source: str = "default"
    buffer_distances_m: list[int] = Field(
        default_factory=lambda: [90, 150, 300],
        min_length=1,
        max_length=5,
    )
    contiguity: Literal["queen", "rook", "k_nearest"] = "queen"
    k_neighbors: int = Field(default=4, ge=1, le=100)
    w_svm: float = Field(default=0.25, ge=0, le=1)
    w_ebm: float = Field(default=0.25, ge=0, le=1)
    w_cbm: float = Field(default=0.25, ge=0, le=1)
    w_hvm: float = Field(default=0.25, ge=0, le=1)

    @model_validator(mode="after")
    def validate_analysis_options(self) -> AnalysisRequest:
        if any(distance <= 0 for distance in self.buffer_distances_m):
            raise ValueError("Buffer distances must be positive integers.")
        if len(set(self.buffer_distances_m)) != len(self.buffer_distances_m):
            raise ValueError("Buffer distances must be unique.")
        if max(self.buffer_distances_m) > DC_SEARCH_BUFFER_M:
            raise ValueError(
                f"Buffer distances cannot exceed {DC_SEARCH_BUFFER_M:,} m."
            )
        if sum((self.w_svm, self.w_ebm, self.w_cbm, self.w_hvm)) <= 0:
            raise ValueError("At least one MCDA weight must be greater than zero.")
        return self


@dataclass
class AnalysisJob:
    job_id: str
    state: str
    county: str
    area_name: str
    pipeline_command: list[str] = field(repr=False)
    status: str = "queued"
    message: str = "Waiting to start."
    logs: list[str] = field(default_factory=list)


@lru_cache(maxsize=1)
def _county_lookup() -> pd.DataFrame:
    """Load the EJI county index once for selectors and request validation."""
    eji_path = find_gdb(EJI_GDB)
    return load_county_lookup(eji_path)


def _available_areas() -> list[dict[str, str]]:
    lookup = _county_lookup()
    return [
        {
            "state": str(row[STATE_NAME_COL]),
            "state_abbr": str(row[STATE_ABBR_COL]),
            "county": str(row[COUNTY_COL]),
            "county_geoid": str(row["county_geoid"]),
        }
        for _, row in lookup.iterrows()
    ]


def _available_land_use_sources() -> list[dict[str, str]]:
    excluded = {"context", "data_center_information"}
    sources = [
        {"value": "default", "label": "Automatic county default"},
        {"value": "none", "label": "No land-use layer"},
    ]
    for path in sorted(RAW_DIR.iterdir()):
        if path.name.lower() in excluded or path.suffix.lower() == ".gdb":
            continue
        if (
            (path.is_dir() and find_vector_files(path))
            or (
                path.is_file()
                and path.suffix.lower() in {".shp", ".geojson", ".gpkg"}
            )
        ):
            sources.append({"value": path.name, "label": path.name})
    return sources


def _pipeline_command(
    request: AnalysisRequest,
    state: str,
    county: str,
) -> list[str]:
    """Build a CLI invocation from the UI's supported analysis options."""
    valid_sources = {source["value"] for source in _available_land_use_sources()}
    if request.land_use_source not in valid_sources:
        raise ValueError("The selected land-use source is not available.")
    land_use_file = (
        LAND_USE_DEFAULT if request.land_use_source == "default"
        else request.land_use_source
    )
    command = [
        sys.executable,
        "-m",
        "dc_impacts",
        "--state",
        state,
        "--county",
        county,
        "--land_use_file",
        land_use_file,
        "--overwrite",
        "-sv",
    ]
    for distance in request.buffer_distances_m:
        command.extend(["--buffer-distance", str(distance)])
    command.extend(
        [
            "--contiguity",
            request.contiguity,
            "--k-neighbors",
            str(request.k_neighbors),
            "--w-svm",
            str(request.w_svm),
            "--w-ebm",
            str(request.w_ebm),
            "--w-cbm",
            str(request.w_cbm),
            "--w-hvm",
            str(request.w_hvm),
        ]
    )
    return command


def _run_pipeline(job: AnalysisJob) -> None:
    with _jobs_lock:
        job.status = "running"
        job.message = "Running the analysis pipeline."

    command = job.pipeline_command
    logger.info("Starting analysis job %s: %s", job.job_id, command)
    try:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if process.stdout is None:
            raise RuntimeError("Could not read the pipeline process output.")
        for output_line in process.stdout:
            line = output_line.rstrip()
            if line:
                with _jobs_lock:
                    job.logs.append(line)
                    del job.logs[:-30]
                    job.message = line
        return_code = process.wait()
        if return_code != 0:
            details = "\n".join(job.logs[-10:])
            raise RuntimeError(
                f"Pipeline exited with status {return_code}."
                + (f"\n{details}" if details else "")
            )

        sevi_path = SEVI_DIR / f"composite_sevi_{job.area_name}.geojson"
        if not sevi_path.is_file():
            raise FileNotFoundError(
                f"Pipeline completed without producing {sevi_path.name}."
            )

        with _jobs_lock:
            job.status = "completed"
            job.message = "Analysis complete."
    except Exception as error:
        logger.exception("Analysis job %s failed", job.job_id)
        with _jobs_lock:
            job.status = "failed"
            job.message = str(error)


def _job_response(job: AnalysisJob) -> dict:
    response = asdict(job)
    response.pop("pipeline_command")
    return response


def _get_job(job_id: str) -> AnalysisJob:
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Analysis job not found.")
    return job


def _geojson_for_map(path: Path, label: str, simplify: bool = False) -> dict | None:
    if not path.is_file():
        return None
    layer = gpd.read_file(path)
    if layer.crs is None:
        raise ValueError(f"{label} layer has no CRS: {path.name}")
    if simplify:
        if "LU_CLASS" not in layer.columns:
            raise ValueError(f"Land-use layer is missing 'LU_CLASS': {path.name}")
        geometry_name = layer.geometry.name
        layer = layer[["LU_CLASS", geometry_name]].dropna(subset=["LU_CLASS"])
        layer = layer.dissolve(by="LU_CLASS", as_index=False)
        layer[geometry_name] = layer.geometry.simplify(5, preserve_topology=True)
    layer = layer.to_crs("EPSG:4326")
    return json.loads(layer.to_json(drop_id=True, na="null"))


def _analysis_result(job: AnalysisJob) -> dict:
    area_name = job.area_name
    sevi_path = SEVI_DIR / f"composite_sevi_{area_name}.geojson"
    if not sevi_path.is_file():
        raise HTTPException(
            status_code=500,
            detail=f"Composite SEVI output is missing: {sevi_path.name}",
        )

    summary_path = OVERLAYS_DIR / f"buffer_land_use_summary_{area_name}.csv"
    summary = (
        json.loads(pd.read_csv(summary_path).to_json(orient="records"))
        if summary_path.is_file()
        else []
    )
    land_use_path = OVERLAYS_DIR / f"land_use_classified_{area_name}.geojson"
    composite_lisa_path = SPATIAL_DIR / f"lisa_hotspots_composite_sevi_{area_name}.geojson"
    return {
        "area": {
            "state": job.state,
            "county": job.county,
            "name": area_name,
        },
        "layers": {
            "sevi": _geojson_for_map(sevi_path, "Composite SEVI"),
            "composite_lisa": _geojson_for_map(
                composite_lisa_path,
                "Composite LISA hotspots",
            ),
            "data_centers": _geojson_for_map(
                OVERLAYS_DIR / f"data_centers_{area_name}.geojson",
                "Data centers",
            ),
            "impact_buffers": _geojson_for_map(
                OVERLAYS_DIR / f"impact_buffers_{area_name}.geojson",
                "Impact buffers",
            ),
            "land_use": _geojson_for_map(
                land_use_path,
                "Land use",
                simplify=True,
            ),
        },
        "buffer_land_use_summary": summary,
    }


@app.get("/", include_in_schema=False)
def frontend() -> FileResponse:
    page = APP_DIR / "index.html"
    if not page.is_file():
        raise HTTPException(status_code=404, detail="Frontend page is not installed.")
    return FileResponse(page)


@app.get("/api/areas")
def list_areas() -> dict:
    try:
        return {"areas": _available_areas()}
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.get("/api/land-use-sources")
def list_land_use_sources() -> dict:
    try:
        return {"sources": _available_land_use_sources()}
    except OSError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/api/analysis", status_code=status.HTTP_202_ACCEPTED)
def start_analysis(request: AnalysisRequest) -> dict:
    try:
        area = resolve_county(_county_lookup(), request.county, request.state)
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    try:
        command = _pipeline_command(request, area["state"], area["county"])
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    with _jobs_lock:
        active_jobs = sum(job.status in {"queued", "running"} for job in _jobs.values())
        if active_jobs >= _MAX_QUEUED_JOBS:
            raise HTTPException(
                status_code=429,
                detail="The analysis queue is full. Try again when a run completes.",
            )
        job = AnalysisJob(
            job_id=str(uuid.uuid4()),
            state=area["state"],
            county=area["county"],
            area_name=area["label"],
            pipeline_command=command,
        )
        _jobs[job.job_id] = job
        _executor.submit(_run_pipeline, job)
        return _job_response(job)


@app.get("/api/analysis/{job_id}")
def analysis_status(job_id: str) -> dict:
    return _job_response(_get_job(job_id))


@app.get("/api/analysis/{job_id}/result")
def analysis_result(job_id: str) -> dict:
    job = _get_job(job_id)
    if job.status != "completed":
        raise HTTPException(
            status_code=409,
            detail="Analysis results are available after the job completes.",
        )
    try:
        return _analysis_result(job)
    except (OSError, ValueError) as error:
        logger.exception("Could not load results for job %s", job_id)
        raise HTTPException(status_code=500, detail=str(error)) from error


def run() -> None:
    """Run the local web app; hosted deployments can launch the ASGI app directly."""
    import uvicorn

    uvicorn.run("dc_impacts.api:app", host="127.0.0.1", port=8000)
