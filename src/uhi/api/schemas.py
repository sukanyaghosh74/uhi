"""API schemas for UHI project."""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


class UHIGlobalMapResponse(BaseModel):
    """Response schema for global UHI map endpoint."""
    
    file_url: str = Field(..., description="URL to the global UHI map GeoTIFF")
    resolution: str = Field(..., description="Resolution of the map")
    units: str = Field(..., description="Units of the UHI values")
    projection: str = Field(..., description="Coordinate reference system")
    date_generated: str = Field(..., description="ISO8601 timestamp of generation")


class FactorImportanceResponse(BaseModel):
    """Response schema for factor importance endpoint."""
    
    factor_importance: List[dict] = Field(..., description="List of factor importance scores")


class FactorImportanceItem(BaseModel):
    """Schema for individual factor importance item."""
    
    factor: str = Field(..., description="Factor name")
    score: float = Field(..., description="Importance score")


class UHIHighwayMapResponse(BaseModel):
    """Response schema for highway UHI map endpoint."""
    
    file_url: str = Field(..., description="URL to the highway UHI map GeoTIFF")
    buffer_m: int = Field(..., description="Buffer distance in meters")
    units: str = Field(..., description="Units of the UHI values")
    projection: str = Field(..., description="Coordinate reference system")
    date_generated: str = Field(..., description="ISO8601 timestamp of generation")


class HealthResponse(BaseModel):
    """Response schema for health check endpoint."""
    
    status: str = Field(..., description="Service status")
    timestamp: str = Field(..., description="Current timestamp")
    version: str = Field(..., description="API version")


class ErrorResponse(BaseModel):
    """Response schema for error endpoints."""
    
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    timestamp: str = Field(..., description="Error timestamp")
