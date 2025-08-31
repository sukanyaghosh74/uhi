"""Static file mounting for UHI API."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from ..config import config


def mount_static_files(app: FastAPI) -> None:
    """Mount static file directories to FastAPI app.
    
    Args:
        app: FastAPI application instance
    """
    # Mount artifacts directory
    artifacts_dir = config.ARTIFACT_DIR
    
    if artifacts_dir.exists():
        # Mount individual subdirectories
        for subdir in ["uhi", "highway", "importance", "model"]:
            subdir_path = artifacts_dir / subdir
            if subdir_path.exists():
                app.mount(f"/static/{subdir}", StaticFiles(directory=str(subdir_path)), name=f"static_{subdir}")
    
    # Mount cache directory if it exists
    cache_dir = config.CACHE_DIR
    if cache_dir.exists():
        app.mount("/static/cache", StaticFiles(directory=str(cache_dir)), name="static_cache")
