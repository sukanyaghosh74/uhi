"""Geospatial utilities for UHI project."""

import numpy as np
from typing import List, Tuple, Union

import geopandas as gpd
import rasterio
import xarray as xr
from pyproj import CRS, Transformer
from rasterio.warp import calculate_default_transform, reproject, Resampling
from shapely.geometry import box, Point, Polygon
from shapely.ops import transform

from .logging import get_logger

logger = get_logger(__name__)


def create_bbox_polygon(
    bounds: Tuple[float, float, float, float], crs: str = "EPSG:4326"
) -> Polygon:
    """Create a polygon from bounding box coordinates.
    
    Args:
        bounds: Bounding box (minx, miny, maxx, maxy)
        crs: Coordinate reference system
        
    Returns:
        Shapely polygon
    """
    minx, miny, maxx, maxy = bounds
    return box(minx, miny, maxx, maxy)


def reproject_geometry(
    geometry: Union[Point, Polygon], src_crs: str, dst_crs: str
) -> Union[Point, Polygon]:
    """Reproject geometry between coordinate systems.
    
    Args:
        geometry: Input geometry
        src_crs: Source coordinate reference system
        dst_crs: Target coordinate reference system
        
    Returns:
        Reprojected geometry
    """
    transformer = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    return transform(transformer.transform, geometry)


def create_grid(
    bounds: Tuple[float, float, float, float],
    resolution: float,
    crs: str = "EPSG:4326",
) -> xr.Dataset:
    """Create a regular grid dataset.
    
    Args:
        bounds: Bounding box (minx, miny, maxx, maxy)
        resolution: Grid resolution in units of CRS
        crs: Coordinate reference system
        
    Returns:
        Dataset with x and y coordinates
    """
    minx, miny, maxx, maxy = bounds
    
    # Create coordinate arrays
    x_coords = np.arange(minx, maxx + resolution, resolution)
    y_coords = np.arange(miny, maxy + resolution, resolution)
    
    # Create dataset
    ds = xr.Dataset(
        coords={
            "x": x_coords,
            "y": y_coords,
        }
    )
    
    # Add CRS information
    ds.rio.write_crs(crs, inplace=True)
    
    return ds


def resample_to_grid(
    data: xr.DataArray,
    target_grid: xr.Dataset,
    method: str = "linear",
) -> xr.DataArray:
    """Resample data to target grid.
    
    Args:
        data: Input DataArray
        target_grid: Target grid dataset
        method: Interpolation method
        
    Returns:
        Resampled DataArray
    """
    return data.interp(
        x=target_grid.x,
        y=target_grid.y,
        method=method,
        assume_sorted=True,
    )


def buffer_geometry(
    geometry: Union[Point, Polygon], distance: float, crs: str = "EPSG:4326"
) -> Polygon:
    """Create buffer around geometry.
    
    Args:
        geometry: Input geometry
        distance: Buffer distance in units of CRS
        crs: Coordinate reference system
        
    Returns:
        Buffered polygon
    """
    # Convert to projected CRS for accurate buffering
    if crs == "EPSG:4326":
        # Use a local UTM projection for buffering
        centroid = geometry.centroid
        utm_zone = int((centroid.x + 180) / 6) + 1
        utm_crs = f"EPSG:{32600 + utm_zone}" if centroid.y >= 0 else f"EPSG:{32700 + utm_zone}"
        
        # Reproject to UTM
        transformer = Transformer.from_crs(crs, utm_crs, always_xy=True)
        geom_utm = transform(transformer.transform, geometry)
        
        # Buffer in UTM
        buffered_utm = geom_utm.buffer(distance)
        
        # Reproject back to WGS84
        transformer_back = Transformer.from_crs(utm_crs, crs, always_xy=True)
        return transform(transformer_back.transform, buffered_utm)
    else:
        return geometry.buffer(distance)


def calculate_area_km2(geometry: Polygon, crs: str = "EPSG:4326") -> float:
    """Calculate area of geometry in square kilometers.
    
    Args:
        geometry: Input geometry
        crs: Coordinate reference system
        
    Returns:
        Area in square kilometers
    """
    if crs == "EPSG:4326":
        # Convert to equal area projection for accurate area calculation
        centroid = geometry.centroid
        if centroid.y >= 0:
            area_crs = "EPSG:6933"  # World Mollweide Equal Area
        else:
            area_crs = "EPSG:6933"  # World Mollweide Equal Area
        
        transformer = Transformer.from_crs(crs, area_crs, always_xy=True)
        geom_proj = transform(transformer.transform, geometry)
        area_m2 = geom_proj.area
        return area_m2 / 1_000_000  # Convert to km²
    else:
        # Assume CRS units are meters
        area_m2 = geometry.area
        return area_m2 / 1_000_000  # Convert to km²


def create_mask_from_geometry(
    geometry: Union[Point, Polygon],
    grid: xr.Dataset,
    buffer_distance: float = 0.0,
) -> xr.DataArray:
    """Create binary mask from geometry.
    
    Args:
        geometry: Input geometry
        grid: Target grid dataset
        buffer_distance: Optional buffer distance
        
    Returns:
        Binary mask DataArray
    """
    if buffer_distance > 0:
        geometry = buffer_geometry(geometry, buffer_distance)
    
    # Create GeoDataFrame
    gdf = gpd.GeoDataFrame([1], geometry=[geometry], crs=grid.rio.crs)
    
    # Rasterize
    mask = gdf.rasterize(
        grid,
        fill=0,
        default_value=1,
        dtype=np.uint8,
    )
    
    return mask


def calculate_distance_matrix(
    points: List[Tuple[float, float]], crs: str = "EPSG:4326"
) -> np.ndarray:
    """Calculate pairwise distances between points.
    
    Args:
        points: List of (x, y) coordinates
        crs: Coordinate reference system
        
    Returns:
        Distance matrix
    """
    n_points = len(points)
    distances = np.zeros((n_points, n_points))
    
    if crs == "EPSG:4326":
        # Use Haversine formula for WGS84
        for i in range(n_points):
            for j in range(i + 1, n_points):
                x1, y1 = points[i]
                x2, y2 = points[j]
                
                # Convert to radians
                lat1, lon1 = np.radians(y1), np.radians(x1)
                lat2, lon2 = np.radians(y2), np.radians(x2)
                
                # Haversine formula
                dlat = lat2 - lat1
                dlon = lon2 - lon1
                a = (
                    np.sin(dlat / 2) ** 2
                    + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
                )
                c = 2 * np.arcsin(np.sqrt(a))
                distance = 6371 * c  # Earth radius in km
                
                distances[i, j] = distance
                distances[j, i] = distance
    else:
        # Euclidean distance for projected CRS
        for i in range(n_points):
            for j in range(i + 1, n_points):
                x1, y1 = points[i]
                x2, y2 = points[j]
                distance = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
                distances[i, j] = distance
                distances[j, i] = distance
    
    return distances


def validate_crs(crs_string: str) -> bool:
    """Validate coordinate reference system string.
    
    Args:
        crs_string: CRS string to validate
        
    Returns:
        True if valid, False otherwise
    """
    try:
        CRS(crs_string)
        return True
    except Exception:
        return False


def get_crs_units(crs_string: str) -> str:
    """Get units of coordinate reference system.
    
    Args:
        crs_string: CRS string
        
    Returns:
        Units string
    """
    try:
        crs = CRS(crs_string)
        return crs.axis_info[0].unit_name
    except Exception:
        return "unknown"
