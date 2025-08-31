"""Elevation feature extraction for UHI project."""

import numpy as np
from pathlib import Path
from typing import Optional, Union

import xarray as xr

from ..utils.io import load_geotiff, save_geotiff
from ..utils.logging import get_logger

logger = get_logger(__name__)


class ElevationProcessor:
    """Elevation data processor."""
    
    def __init__(self):
        """Initialize elevation processor."""
        pass
    
    def process_elevation(
        self,
        elevation_data: xr.DataArray,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Process elevation data.
        
        Args:
            elevation_data: Elevation data
            output_path: Optional output path
            
        Returns:
            Processed elevation data
        """
        # Add metadata
        elevation_processed = elevation_data.copy()
        elevation_processed.attrs.update({
            "long_name": "Elevation",
            "units": "meters",
            "description": "Digital elevation model",
        })
        
        # Save if output path provided
        if output_path:
            save_geotiff(elevation_processed, output_path)
            logger.info(f"Saved elevation to {output_path}")
        
        return elevation_processed
    
    def calculate_slope(
        self,
        elevation: xr.DataArray,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Calculate slope from elevation.
        
        Args:
            elevation: Elevation data
            output_path: Optional output path
            
        Returns:
            Slope data in degrees
        """
        # Calculate slope using numpy gradient
        dy, dx = np.gradient(elevation.values)
        slope = np.arctan(np.sqrt(dx**2 + dy**2)) * 180 / np.pi
        
        # Create DataArray
        slope_da = xr.DataArray(
            slope,
            coords=elevation.coords,
            dims=elevation.dims,
            attrs={
                "long_name": "Slope",
                "units": "degrees",
                "description": "Slope calculated from elevation",
            }
        )
        
        # Save if output path provided
        if output_path:
            save_geotiff(slope_da, output_path)
            logger.info(f"Saved slope to {output_path}")
        
        return slope_da


def load_elevation_data(filepath: Union[str, Path]) -> xr.DataArray:
    """Load elevation data from file.
    
    Args:
        filepath: Input file path
        
    Returns:
        Elevation DataArray
    """
    return load_geotiff(filepath)
