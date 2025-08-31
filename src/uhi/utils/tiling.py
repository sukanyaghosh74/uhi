"""Tiling utilities for processing large datasets."""

import math
from typing import Generator, Tuple

import numpy as np
import xarray as xr

from .logging import get_logger

logger = get_logger(__name__)


def create_tiles(
    width: int,
    height: int,
    tile_size: int = 512,
    overlap: int = 0,
) -> Generator[Tuple[int, int, int, int], None, None]:
    """Create tile indices for processing large datasets.
    
    Args:
        width: Total width of dataset
        height: Total height of dataset
        tile_size: Size of each tile
        overlap: Overlap between tiles
        
    Yields:
        Tuple of (x_start, y_start, x_end, y_end) for each tile
    """
    for y in range(0, height, tile_size - overlap):
        for x in range(0, width, tile_size - overlap):
            x_end = min(x + tile_size, width)
            y_end = min(y + tile_size, height)
            yield (x, y, x_end, y_end)


def extract_tile(
    data: xr.DataArray,
    x_start: int,
    y_start: int,
    x_end: int,
    y_end: int,
) -> xr.DataArray:
    """Extract a tile from a DataArray.
    
    Args:
        data: Input DataArray
        x_start: Start x index
        y_start: Start y index
        x_end: End x index
        y_end: End y index
        
    Returns:
        Extracted tile DataArray
    """
    return data.isel(x=slice(x_start, x_end), y=slice(y_start, y_end))


def merge_tiles(
    tiles: list,
    tile_coords: list,
    original_shape: Tuple[int, int],
    dtype: str = "float32",
) -> xr.DataArray:
    """Merge tiles back into a single DataArray.
    
    Args:
        tiles: List of tile DataArrays
        tile_coords: List of tile coordinates (x_start, y_start, x_end, y_end)
        original_shape: Original shape (height, width)
        dtype: Data type
        
    Returns:
        Merged DataArray
    """
    height, width = original_shape
    merged = np.full((height, width), np.nan, dtype=dtype)
    
    for tile, (x_start, y_start, x_end, y_end) in zip(tiles, tile_coords):
        tile_data = tile.values
        merged[y_start:y_end, x_start:x_end] = tile_data
    
    return xr.DataArray(
        merged,
        dims=["y", "x"],
        coords={
            "y": np.arange(height),
            "x": np.arange(width),
        },
    )


def calculate_optimal_tile_size(
    memory_limit_gb: float = 4.0,
    data_type_size: int = 4,
    num_bands: int = 1,
) -> int:
    """Calculate optimal tile size based on memory constraints.
    
    Args:
        memory_limit_gb: Memory limit in GB
        data_type_size: Size of data type in bytes
        num_bands: Number of bands
        
    Returns:
        Optimal tile size
    """
    memory_limit_bytes = memory_limit_gb * 1024**3
    max_pixels = memory_limit_bytes / (data_type_size * num_bands)
    tile_size = int(math.sqrt(max_pixels))
    
    # Round to nearest power of 2 for efficiency
    tile_size = 2 ** int(math.log2(tile_size))
    
    return max(64, min(tile_size, 1024))  # Between 64 and 1024


def process_in_tiles(
    data: xr.DataArray,
    tile_size: int = 512,
    overlap: int = 0,
    process_func=None,
    **kwargs,
) -> xr.DataArray:
    """Process large dataset in tiles.
    
    Args:
        data: Input DataArray
        tile_size: Size of each tile
        overlap: Overlap between tiles
        process_func: Function to apply to each tile
        **kwargs: Additional arguments for process_func
        
    Returns:
        Processed DataArray
    """
    if process_func is None:
        return data
    
    height, width = data.shape
    tiles = []
    tile_coords = []
    
    for x_start, y_start, x_end, y_end in create_tiles(
        width, height, tile_size, overlap
    ):
        tile = extract_tile(data, x_start, y_start, x_end, y_end)
        processed_tile = process_func(tile, **kwargs)
        tiles.append(processed_tile)
        tile_coords.append((x_start, y_start, x_end, y_end))
    
    return merge_tiles(tiles, tile_coords, (height, width))


def create_pyramid_levels(
    data: xr.DataArray,
    max_levels: int = 5,
    scale_factor: float = 2.0,
) -> list:
    """Create pyramid levels for multi-resolution processing.
    
    Args:
        data: Input DataArray
        max_levels: Maximum number of pyramid levels
        scale_factor: Scale factor between levels
        
    Returns:
        List of DataArrays at different resolutions
    """
    levels = [data]
    
    for level in range(1, max_levels):
        current = levels[-1]
        
        # Downsample by scale_factor
        new_height = int(current.shape[0] / scale_factor)
        new_width = int(current.shape[1] / scale_factor)
        
        if new_height < 1 or new_width < 1:
            break
        
        # Simple downsampling (could be improved with proper resampling)
        downsampled = current.isel(
            y=slice(0, new_height * int(scale_factor), int(scale_factor)),
            x=slice(0, new_width * int(scale_factor), int(scale_factor)),
        )
        
        levels.append(downsampled)
    
    return levels


def calculate_tile_statistics(
    data: xr.DataArray,
    tile_size: int = 512,
) -> dict:
    """Calculate statistics for each tile.
    
    Args:
        data: Input DataArray
        tile_size: Size of each tile
        
    Returns:
        Dictionary with tile statistics
    """
    height, width = data.shape
    stats = {
        "tiles": [],
        "total_tiles": 0,
        "valid_tiles": 0,
    }
    
    for x_start, y_start, x_end, y_end in create_tiles(width, height, tile_size):
        tile = extract_tile(data, x_start, y_start, x_end, y_end)
        
        tile_stats = {
            "coords": (x_start, y_start, x_end, y_end),
            "shape": tile.shape,
            "min": float(tile.min()),
            "max": float(tile.max()),
            "mean": float(tile.mean()),
            "std": float(tile.std()),
            "valid_pixels": int((~tile.isnull()).sum()),
            "total_pixels": int(tile.size),
        }
        
        stats["tiles"].append(tile_stats)
        stats["total_tiles"] += 1
        
        if tile_stats["valid_pixels"] > 0:
            stats["valid_tiles"] += 1
    
    return stats
