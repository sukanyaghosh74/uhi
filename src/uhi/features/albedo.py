"""Albedo feature extraction for UHI project."""

import numpy as np
from pathlib import Path
from typing import Optional, Union

import xarray as xr

from ..utils.io import load_geotiff, save_geotiff
from ..utils.logging import get_logger

logger = get_logger(__name__)


class AlbedoProcessor:
    """Albedo data processor."""
    
    def __init__(self):
        """Initialize albedo processor."""
        pass
    
    def process_albedo(
        self,
        albedo_data: xr.DataArray,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Process albedo data.
        
        Args:
            albedo_data: Albedo data
            output_path: Optional output path
            
        Returns:
            Processed albedo data
        """
        # Ensure albedo is in valid range [0, 1]
        albedo_processed = albedo_data.clip(0, 1)
        
        # Add metadata
        albedo_processed.attrs.update({
            "long_name": "Surface Albedo",
            "units": "dimensionless",
            "valid_range": [0.0, 1.0],
            "description": "Surface albedo (reflectance)",
        })
        
        # Save if output path provided
        if output_path:
            save_geotiff(albedo_processed, output_path)
            logger.info(f"Saved albedo to {output_path}")
        
        return albedo_processed


def load_albedo_data(filepath: Union[str, Path]) -> xr.DataArray:
    """Load albedo data from file.
    
    Args:
        filepath: Input file path
        
    Returns:
        Albedo DataArray
    """
    return load_geotiff(filepath)
