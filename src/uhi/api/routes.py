"""API routes for UHI project."""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse

from ..config import config
from ..utils.io import load_json
from ..utils.logging import get_logger
from . import schemas

logger = get_logger(__name__)

router = APIRouter()


@router.get("/", response_model=schemas.HealthResponse)
async def health_check():
    """Health check endpoint."""
    return schemas.HealthResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        version="0.1.0"
    )


@router.get("/uhi/global-map", response_model=schemas.UHIGlobalMapResponse)
async def get_global_uhi_map():
    """Get global UHI map information."""
    try:
        # Check if global UHI map exists
        uhi_map_path = config.ARTIFACT_DIR / "uhi" / "global_uhi_map.tif"
        
        if not uhi_map_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Global UHI map not found. Please run the UHI computation pipeline first."
            )
        
        # Load metadata if available
        metadata_path = config.ARTIFACT_DIR / "uhi" / "global_uhi_map_metadata.json"
        if metadata_path.exists():
            metadata = load_json(metadata_path)
            return schemas.UHIGlobalMapResponse(**metadata)
        
        # Return default metadata
        return schemas.UHIGlobalMapResponse(
            file_url="http://localhost:8000/static/uhi/global_uhi_map.tif",
            resolution="1000m",
            units="Celsius",
            projection="EPSG:4326",
            date_generated=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Error getting global UHI map: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}"
        )


@router.get("/uhi/factor-importance", response_model=schemas.FactorImportanceResponse)
async def get_factor_importance():
    """Get factor importance data."""
    try:
        # Check if factor importance file exists
        importance_path = config.ARTIFACT_DIR / "importance" / "factor_importance.json"
        
        if not importance_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Factor importance data not found. Please run the model training pipeline first."
            )
        
        # Load factor importance data
        importance_data = load_json(importance_path)
        
        return schemas.FactorImportanceResponse(**importance_data)
        
    except Exception as e:
        logger.error(f"Error getting factor importance: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}"
        )


@router.get("/uhi/highway-map", response_model=schemas.UHIHighwayMapResponse)
async def get_highway_uhi_map():
    """Get highway UHI map information."""
    try:
        # Check if highway UHI map exists
        highway_map_path = config.ARTIFACT_DIR / "highway" / "highway_uhi_map.tif"
        
        if not highway_map_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Highway UHI map not found. Please run the highway UHI computation pipeline first."
            )
        
        # Load metadata if available
        metadata_path = config.ARTIFACT_DIR / "highway" / "highway_uhi_map_metadata.json"
        if metadata_path.exists():
            metadata = load_json(metadata_path)
            return schemas.UHIHighwayMapResponse(**metadata)
        
        # Return default metadata
        return schemas.UHIHighwayMapResponse(
            file_url="http://localhost:8000/static/highway/highway_uhi_map.tif",
            buffer_m=config.BUFFER_M,
            units="Celsius",
            projection="EPSG:4326",
            date_generated=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Error getting highway UHI map: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}"
        )


@router.get("/static/uhi/{filename}")
async def serve_uhi_file(filename: str):
    """Serve UHI static files."""
    try:
        file_path = config.ARTIFACT_DIR / "uhi" / filename
        
        if not file_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"File {filename} not found"
            )
        
        return FileResponse(
            path=file_path,
            filename=filename,
            media_type="application/octet-stream"
        )
        
    except Exception as e:
        logger.error(f"Error serving UHI file {filename}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}"
        )


@router.get("/static/highway/{filename}")
async def serve_highway_file(filename: str):
    """Serve highway UHI static files."""
    try:
        file_path = config.ARTIFACT_DIR / "highway" / filename
        
        if not file_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"File {filename} not found"
            )
        
        return FileResponse(
            path=file_path,
            filename=filename,
            media_type="application/octet-stream"
        )
        
    except Exception as e:
        logger.error(f"Error serving highway file {filename}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}"
        )


@router.get("/static/importance/{filename}")
async def serve_importance_file(filename: str):
    """Serve importance static files."""
    try:
        file_path = config.ARTIFACT_DIR / "importance" / filename
        
        if not file_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"File {filename} not found"
            )
        
        # Determine content type based on file extension
        content_type = "application/json" if filename.endswith(".json") else "text/csv"
        
        return FileResponse(
            path=file_path,
            filename=filename,
            media_type=content_type
        )
        
    except Exception as e:
        logger.error(f"Error serving importance file {filename}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}"
        )


@router.get("/api/info")
async def get_api_info():
    """Get API information."""
    return {
        "name": "UHI API",
        "version": "0.1.0",
        "description": "Global Urban Heat Island Map API",
        "endpoints": {
            "health": "/",
            "global_map": "/uhi/global-map",
            "factor_importance": "/uhi/factor-importance",
            "highway_map": "/uhi/highway-map",
            "static_files": "/static/{category}/{filename}"
        },
        "documentation": "/docs"
    }
