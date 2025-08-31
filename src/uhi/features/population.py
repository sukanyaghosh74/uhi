"""Population feature extraction for UHI project."""

import numpy as np
from pathlib import Path
from typing import Optional, Union

import xarray as xr

from ..utils.io import load_geotiff, save_geotiff
from ..utils.logging import get_logger

logger = get_logger(__name__)


class PopulationProcessor:
    """Population data processor."""
    
    def __init__(self):
        """Initialize population processor."""
        pass
    
    def process_population(
        self,
        population_data: xr.DataArray,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Process population density data.
        
        Args:
            population_data: Population density data
            output_path: Optional output path
            
        Returns:
            Processed population density data
        """
        # Ensure non-negative values
        population_processed = population_data.clip(0)
        
        # Add metadata
        population_processed.attrs.update({
            "long_name": "Population Density",
            "units": "persons/km²",
            "description": "Population density from WorldPop",
        })
        
        # Save if output path provided
        if output_path:
            save_geotiff(population_processed, output_path)
            logger.info(f"Saved population density to {output_path}")
        
        return population_processed


def load_population_data(filepath: Union[str, Path]) -> xr.DataArray:
    """Load population data from file.
    
    Args:
        filepath: Input file path
        
    Returns:
        Population DataArray
    """
    return load_geotiff(filepath)
