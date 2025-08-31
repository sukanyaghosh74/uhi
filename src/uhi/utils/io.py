"""I/O utilities for UHI project."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd
import rasterio
import xarray as xr
from rasterio.transform import from_bounds
from rasterio.warp import calculate_default_transform, reproject, Resampling

from ..config import config
from .logging import get_logger

logger = get_logger(__name__)


def save_json(data: Dict[str, Any], filepath: Union[str, Path]) -> None:
    """Save data to JSON file.
    
    Args:
        data: Data to save
        filepath: Output file path
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)
    
    logger.info(f"Saved JSON to {filepath}")


def load_json(filepath: Union[str, Path]) -> Dict[str, Any]:
    """Load data from JSON file.
    
    Args:
        filepath: Input file path
        
    Returns:
        Loaded data
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"JSON file not found: {filepath}")
    
    with open(filepath, "r") as f:
        data = json.load(f)
    
    logger.info(f"Loaded JSON from {filepath}")
    return data


def save_csv(data: pd.DataFrame, filepath: Union[str, Path]) -> None:
    """Save DataFrame to CSV file.
    
    Args:
        data: DataFrame to save
        filepath: Output file path
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    data.to_csv(filepath, index=False)
    logger.info(f"Saved CSV to {filepath}")


def load_csv(filepath: Union[str, Path]) -> pd.DataFrame:
    """Load DataFrame from CSV file.
    
    Args:
        filepath: Input file path
        
    Returns:
        Loaded DataFrame
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"CSV file not found: {filepath}")
    
    data = pd.read_csv(filepath)
    logger.info(f"Loaded CSV from {filepath}")
    return data


def save_geotiff(
    data: xr.DataArray,
    filepath: Union[str, Path],
    crs: str = "EPSG:4326",
    nodata: float = -9999.0,
    dtype: str = "float32",
    compress: str = "lzw",
    tiled: bool = True,
    blockxsize: int = 256,
    blockysize: int = 256,
) -> None:
    """Save DataArray to GeoTIFF file.
    
    Args:
        data: DataArray to save
        filepath: Output file path
        crs: Coordinate reference system
        nodata: No data value
        dtype: Data type
        compress: Compression method
        tiled: Whether to create tiled TIFF
        blockxsize: Block size in x direction
        blockysize: Block size in y direction
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    # Ensure data has proper coordinates
    if "x" not in data.coords or "y" not in data.coords:
        raise ValueError("DataArray must have 'x' and 'y' coordinates")
    
    # Set nodata
    data = data.where(data != nodata, nodata)
    
    # Save to GeoTIFF
    data.rio.to_raster(
        filepath,
        driver="GTiff",
        crs=crs,
        nodata=nodata,
        dtype=dtype,
        compress=compress,
        tiled=tiled,
        blockxsize=blockxsize,
        blockysize=blockysize,
    )
    
    logger.info(f"Saved GeoTIFF to {filepath}")


def load_geotiff(filepath: Union[str, Path]) -> xr.DataArray:
    """Load DataArray from GeoTIFF file.
    
    Args:
        filepath: Input file path
        
    Returns:
        Loaded DataArray
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"GeoTIFF file not found: {filepath}")
    
    data = xr.open_dataarray(filepath)
    logger.info(f"Loaded GeoTIFF from {filepath}")
    return data


def reproject_raster(
    input_file: Union[str, Path],
    output_file: Union[str, Path],
    dst_crs: str = "EPSG:4326",
    resolution: Optional[float] = None,
    resampling: Resampling = Resampling.bilinear,
) -> None:
    """Reproject raster to target CRS.
    
    Args:
        input_file: Input raster file
        output_file: Output raster file
        dst_crs: Target coordinate reference system
        resolution: Target resolution in units of dst_crs
        resampling: Resampling method
    """
    input_file = Path(input_file)
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with rasterio.open(input_file) as src:
        # Calculate transform
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds
        )
        
        # Update metadata
        kwargs = src.meta.copy()
        kwargs.update(
            {
                "crs": dst_crs,
                "transform": transform,
                "width": width,
                "height": height,
            }
        )
        
        with rasterio.open(output_file, "w", **kwargs) as dst:
            reproject(
                source=rasterio.band(src, 1),
                destination=rasterio.band(dst, 1),
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=transform,
                dst_crs=dst_crs,
                resampling=resampling,
            )
    
    logger.info(f"Reprojected {input_file} to {output_file}")


def create_cog(
    input_file: Union[str, Path],
    output_file: Union[str, Path],
    overview_levels: List[int] = [2, 4, 8, 16],
) -> None:
    """Create Cloud Optimized GeoTIFF (COG).
    
    Args:
        input_file: Input GeoTIFF file
        output_file: Output COG file
        overview_levels: Overview levels to create
    """
    input_file = Path(input_file)
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with rasterio.open(input_file) as src:
        # Create COG
        profile = src.profile.copy()
        profile.update(
            {
                "driver": "GTiff",
                "compress": "lzw",
                "tiled": True,
                "blockxsize": 256,
                "blockysize": 256,
            }
        )
        
        with rasterio.open(output_file, "w", **profile) as dst:
            dst.write(src.read())
            
            # Add overviews
            dst.build_overviews(overview_levels, Resampling.average)
    
    logger.info(f"Created COG from {input_file} to {output_file}")


def get_raster_info(filepath: Union[str, Path]) -> Dict[str, Any]:
    """Get raster file information.
    
    Args:
        filepath: Raster file path
        
    Returns:
        Dictionary with raster information
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"Raster file not found: {filepath}")
    
    with rasterio.open(filepath) as src:
        info = {
            "crs": src.crs.to_string(),
            "bounds": src.bounds,
            "width": src.width,
            "height": src.height,
            "count": src.count,
            "dtype": src.dtypes[0],
            "nodata": src.nodata,
            "transform": src.transform,
            "res": (src.res[0], src.res[1]),
        }
    
    return info
