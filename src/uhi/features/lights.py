"""Nighttime lights feature extraction for UHI project."""

import numpy as np
from pathlib import Path
from typing import Optional, Union

import xarray as xr

from ..utils.io import load_geotiff, save_geotiff
from ..utils.logging import get_logger

logger = get_logger(__name__)


class NighttimeLightsProcessor:
    """Nighttime lights data processor."""
    
    def __init__(self):
        """Initialize nighttime lights processor."""
        pass
    
    def process_nighttime_lights(
        self,
        lights_data: xr.DataArray,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Process nighttime lights data.
        
        Args:
            lights_data: Nighttime lights data
            output_path: Optional output path
            
        Returns:
            Processed nighttime lights data
        """
        # Ensure non-negative values
        lights_processed = lights_data.clip(0)
        
        # Add metadata
        lights_processed.attrs.update({
            "long_name": "Nighttime Lights",
            "units": "nW/cm²/sr",
            "description": "VIIRS nighttime lights radiance",
        })
        
        # Save if output path provided
        if output_path:
            save_geotiff(lights_processed, output_path)
            logger.info(f"Saved nighttime lights to {output_path}")
        
        return lights_processed


def load_nighttime_lights_data(filepath: Union[str, Path]) -> xr.DataArray:
    """Load nighttime lights data from file.
    
    Args:
        filepath: Input file path
        
    Returns:
        Nighttime lights DataArray
    """
    return load_geotiff(filepath)
