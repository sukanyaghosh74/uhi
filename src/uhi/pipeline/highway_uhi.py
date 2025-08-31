"""Highway UHI computation pipeline."""

import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Union

import xarray as xr

from ..config import config
from ..features.roads import RoadsProcessor
from ..utils.geoutils import buffer_geometry
from ..utils.io import load_geotiff, save_geotiff
from ..utils.logging import get_logger

logger = get_logger(__name__)


class HighwayUHIProcessor:
    """Highway UHI computation processor."""
    
    def __init__(self):
        """Initialize highway UHI processor."""
        self.buffer_distance = config.BUFFER_M
        self.roads_processor = RoadsProcessor()
    
    def create_highway_mask(
        self,
        bounds: Tuple[float, float, float, float],
        reference_raster: xr.DataArray,
        road_types: Optional[list] = None,
        buffer_distance: Optional[float] = None,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Create highway mask for UHI computation.
        
        Args:
            bounds: Bounding box (minx, miny, maxx, maxy)
            reference_raster: Reference raster for grid
            road_types: List of road types to include
            buffer_distance: Buffer distance in meters
            output_path: Optional output path
            
        Returns:
            Highway mask DataArray
        """
        if road_types is None:
            road_types = ["motorway", "trunk", "primary"]
        
        buffer_distance = buffer_distance or self.buffer_distance
        
        # Process roads
        highway_mask = self.roads_processor.process_roads(
            bounds, reference_raster, road_types, buffer_distance, output_path
        )
        
        return highway_mask
    
    def compute_highway_uhi(
        self,
        uhi: xr.DataArray,
        highway_mask: xr.DataArray,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Compute UHI along highways.
        
        Args:
            uhi: UHI intensity data
            highway_mask: Highway mask
            output_path: Optional output path
            
        Returns:
            Highway UHI DataArray
        """
        # Mask UHI to highway areas
        highway_uhi = uhi.where(highway_mask == 1, uhi.attrs.get("nodata", -9999.0))
        
        # Add metadata
        highway_uhi.attrs.update({
            "long_name": "Highway Urban Heat Island",
            "units": "Celsius",
            "description": f"UHI along major roads with {self.buffer_distance}m buffer",
            "buffer_distance_m": self.buffer_distance,
        })
        
        # Save if output path provided
        if output_path:
            save_geotiff(highway_uhi, output_path)
            logger.info(f"Saved highway UHI to {output_path}")
        
        return highway_uhi
    
    def compute_highway_uhi_statistics(
        self,
        highway_uhi: xr.DataArray,
    ) -> dict:
        """Compute highway UHI statistics.
        
        Args:
            highway_uhi: Highway UHI DataArray
            
        Returns:
            Dictionary of highway UHI statistics
        """
        # Get valid UHI values (exclude nodata)
        nodata = highway_uhi.attrs.get("nodata", -9999.0)
        valid_uhi = highway_uhi.where(highway_uhi != nodata)
        
        # Calculate statistics
        stats = {
            "mean": float(valid_uhi.mean()),
            "std": float(valid_uhi.std()),
            "min": float(valid_uhi.min()),
            "max": float(valid_uhi.max()),
            "median": float(valid_uhi.median()),
            "highway_pixels": int((valid_uhi != nodata).sum()),
            "total_pixels": int(valid_uhi.size),
            "buffer_distance_m": self.buffer_distance,
        }
        
        return stats
    
    def process_highway_uhi_pipeline(
        self,
        uhi_path: Union[str, Path],
        bounds: Tuple[float, float, float, float],
        output_path: Union[str, Path],
        road_types: Optional[list] = None,
        buffer_distance: Optional[float] = None,
    ) -> dict:
        """Process highway UHI computation pipeline.
        
        Args:
            uhi_path: UHI intensity file path
            bounds: Bounding box (minx, miny, maxx, maxy)
            output_path: Output highway UHI file path
            road_types: List of road types to include
            buffer_distance: Buffer distance in meters
            
        Returns:
            Dictionary with highway UHI data and statistics
        """
        # Load UHI data
        uhi = load_geotiff(uhi_path)
        
        # Create highway mask
        highway_mask = self.create_highway_mask(
            bounds, uhi, road_types, buffer_distance
        )
        
        # Compute highway UHI
        highway_uhi = self.compute_highway_uhi(uhi, highway_mask, output_path)
        
        # Compute statistics
        stats = self.compute_highway_uhi_statistics(highway_uhi)
        
        return {
            "highway_uhi": highway_uhi,
            "highway_mask": highway_mask,
            "statistics": stats,
        }


def compute_global_highway_uhi(
    uhi_path: Union[str, Path],
    bounds: Tuple[float, float, float, float],
    output_path: Union[str, Path],
    road_types: Optional[list] = None,
    buffer_distance: Optional[float] = None,
) -> dict:
    """Compute global highway UHI map.
    
    Args:
        uhi_path: UHI intensity file path
        bounds: Bounding box (minx, miny, maxx, maxy)
        output_path: Output highway UHI file path
        road_types: List of road types to include
        buffer_distance: Buffer distance in meters
        
    Returns:
        Dictionary with highway UHI data and statistics
    """
    processor = HighwayUHIProcessor()
    return processor.process_highway_uhi_pipeline(
        uhi_path, bounds, output_path, road_types, buffer_distance
    )


def compute_aoi_highway_uhi(
    uhi_path: Union[str, Path],
    bounds: Tuple[float, float, float, float],
    output_path: Union[str, Path],
    road_types: Optional[list] = None,
    buffer_distance: Optional[float] = None,
) -> dict:
    """Compute highway UHI for area of interest.
    
    Args:
        uhi_path: UHI intensity file path
        bounds: Bounding box (minx, miny, maxx, maxy)
        output_path: Output highway UHI file path
        road_types: List of road types to include
        buffer_distance: Buffer distance in meters
        
    Returns:
        Dictionary with highway UHI data and statistics
    """
    processor = HighwayUHIProcessor()
    return processor.process_highway_uhi_pipeline(
        uhi_path, bounds, output_path, road_types, buffer_distance
    )
