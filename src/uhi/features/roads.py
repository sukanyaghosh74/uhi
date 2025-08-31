"""Roads feature extraction for UHI project."""

import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple, Union

import geopandas as gpd
import osmnx as ox
import xarray as xr

from ..config import config
from ..utils.geoutils import create_mask_from_geometry
from ..utils.io import load_geotiff, save_geotiff
from ..utils.logging import get_logger

logger = get_logger(__name__)


class RoadsProcessor:
    """Roads data processor using OSMnx."""
    
    def __init__(self):
        """Initialize roads processor."""
        self.buffer_distance = config.BUFFER_M
        # Configure OSMnx
        ox.config(use_cache=True, log_console=False)
    
    def get_roads_from_osm(
        self,
        bounds: Tuple[float, float, float, float],
        road_types: Optional[List[str]] = None,
    ) -> gpd.GeoDataFrame:
        """Get roads from OpenStreetMap.
        
        Args:
            bounds: Bounding box (minx, miny, maxx, maxy)
            road_types: List of road types to include
            
        Returns:
            GeoDataFrame of roads
        """
        if road_types is None:
            road_types = ["motorway", "trunk", "primary", "secondary"]
        
        minx, miny, maxx, maxy = bounds
        
        # Create polygon from bounds
        polygon = ox.utils_geo.bbox_to_poly(minx, miny, maxx, maxy)
        
        # Get roads from OSM
        roads = ox.graph_from_polygon(
            polygon,
            network_type="drive",
            simplify=True,
            retain_all=False,
            truncate_by_edge=True,
        )
        
        # Convert to GeoDataFrame
        roads_gdf = ox.graph_to_gdfs(roads, nodes=False, edges=True)
        
        # Filter by road types
        if road_types:
            roads_gdf = roads_gdf[roads_gdf["highway"].isin(road_types)]
        
        logger.info(f"Retrieved {len(roads_gdf)} roads from OSM")
        
        return roads_gdf
    
    def create_road_buffer(
        self,
        roads_gdf: gpd.GeoDataFrame,
        buffer_distance: Optional[float] = None,
    ) -> gpd.GeoDataFrame:
        """Create buffer around roads.
        
        Args:
            roads_gdf: Roads GeoDataFrame
            buffer_distance: Buffer distance in meters
            
        Returns:
            Buffered roads GeoDataFrame
        """
        buffer_distance = buffer_distance or self.buffer_distance
        
        # Create buffer around roads
        buffered_roads = roads_gdf.copy()
        buffered_roads["geometry"] = buffered_roads.geometry.buffer(buffer_distance)
        
        # Dissolve overlapping buffers
        buffered_roads = buffered_roads.dissolve(by="highway")
        
        logger.info(f"Created {buffer_distance}m buffer around roads")
        
        return buffered_roads
    
    def rasterize_roads(
        self,
        roads_gdf: gpd.GeoDataFrame,
        reference_raster: xr.DataArray,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Rasterize roads to match reference raster.
        
        Args:
            roads_gdf: Roads GeoDataFrame
            reference_raster: Reference raster for grid
            output_path: Optional output path
            
        Returns:
            Rasterized roads mask
        """
        # Rasterize roads
        road_mask = roads_gdf.rasterize(
            reference_raster,
            fill=0,
            default_value=1,
            dtype=np.uint8,
        )
        
        # Add metadata
        road_mask.attrs.update({
            "long_name": "Roads Mask",
            "units": "binary",
            "description": "Major roads mask",
        })
        
        # Save if output path provided
        if output_path:
            save_geotiff(road_mask, output_path)
            logger.info(f"Saved roads mask to {output_path}")
        
        return road_mask
    
    def process_roads(
        self,
        bounds: Tuple[float, float, float, float],
        reference_raster: xr.DataArray,
        road_types: Optional[List[str]] = None,
        buffer_distance: Optional[float] = None,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Process roads data end-to-end.
        
        Args:
            bounds: Bounding box (minx, miny, maxx, maxy)
            reference_raster: Reference raster for grid
            road_types: List of road types to include
            buffer_distance: Buffer distance in meters
            output_path: Optional output path
            
        Returns:
            Roads mask DataArray
        """
        # Get roads from OSM
        roads_gdf = self.get_roads_from_osm(bounds, road_types)
        
        if roads_gdf.empty:
            logger.warning("No roads found in the specified area")
            # Return empty mask
            empty_mask = xr.zeros_like(reference_raster, dtype=np.uint8)
            empty_mask.attrs.update({
                "long_name": "Roads Mask",
                "units": "binary",
                "description": "Empty roads mask",
            })
            return empty_mask
        
        # Create buffer
        buffered_roads = self.create_road_buffer(roads_gdf, buffer_distance)
        
        # Rasterize
        road_mask = self.rasterize_roads(buffered_roads, reference_raster, output_path)
        
        return road_mask


def load_roads_data(filepath: Union[str, Path]) -> xr.DataArray:
    """Load roads data from file.
    
    Args:
        filepath: Input file path
        
    Returns:
        Roads DataArray
    """
    return load_geotiff(filepath)
