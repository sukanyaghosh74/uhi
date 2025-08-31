"""Validation utilities for UHI project."""

import numpy as np
from typing import Any, Dict, List, Optional, Tuple, Union

import xarray as xr

from .logging import get_logger

logger = get_logger(__name__)


def validate_dataarray(
    data: xr.DataArray,
    expected_dims: Optional[List[str]] = None,
    expected_shape: Optional[Tuple[int, ...]] = None,
    expected_crs: Optional[str] = None,
    check_nodata: bool = True,
    nodata_value: float = -9999.0,
) -> bool:
    """Validate DataArray structure and properties.
    
    Args:
        data: DataArray to validate
        expected_dims: Expected dimension names
        expected_shape: Expected shape
        expected_crs: Expected coordinate reference system
        check_nodata: Whether to check for nodata values
        nodata_value: Expected nodata value
        
    Returns:
        True if valid, False otherwise
    """
    try:
        # Check if it's a DataArray
        if not isinstance(data, xr.DataArray):
            logger.error("Data is not a DataArray")
            return False
        
        # Check dimensions
        if expected_dims:
            if not all(dim in data.dims for dim in expected_dims):
                logger.error(f"Missing expected dimensions: {expected_dims}")
                return False
        
        # Check shape
        if expected_shape:
            if data.shape != expected_shape:
                logger.error(f"Shape mismatch: expected {expected_shape}, got {data.shape}")
                return False
        
        # Check CRS
        if expected_crs:
            if hasattr(data, "rio") and hasattr(data.rio, "crs"):
                if data.rio.crs.to_string() != expected_crs:
                    logger.error(f"CRS mismatch: expected {expected_crs}, got {data.rio.crs}")
                    return False
        
        # Check nodata
        if check_nodata:
            if hasattr(data, "rio") and hasattr(data.rio, "nodata"):
                if data.rio.nodata != nodata_value:
                    logger.warning(f"Nodata value mismatch: expected {nodata_value}, got {data.rio.nodata}")
        
        return True
        
    except Exception as e:
        logger.error(f"Validation error: {e}")
        return False


def validate_raster_bounds(
    data: xr.DataArray,
    expected_bounds: Tuple[float, float, float, float],
    tolerance: float = 1e-6,
) -> bool:
    """Validate raster bounds.
    
    Args:
        data: DataArray to validate
        expected_bounds: Expected bounds (minx, miny, maxx, maxy)
        tolerance: Tolerance for floating point comparison
        
    Returns:
        True if valid, False otherwise
    """
    try:
        if not hasattr(data, "rio") or not hasattr(data.rio, "bounds"):
            logger.error("DataArray does not have bounds information")
            return False
        
        actual_bounds = data.rio.bounds
        expected_minx, expected_miny, expected_maxx, expected_maxy = expected_bounds
        actual_minx, actual_miny, actual_maxx, actual_maxy = actual_bounds
        
        # Check bounds with tolerance
        if (abs(actual_minx - expected_minx) > tolerance or
            abs(actual_miny - expected_miny) > tolerance or
            abs(actual_maxx - expected_maxx) > tolerance or
            abs(actual_maxy - expected_maxy) > tolerance):
            logger.error(f"Bounds mismatch: expected {expected_bounds}, got {actual_bounds}")
            return False
        
        return True
        
    except Exception as e:
        logger.error(f"Bounds validation error: {e}")
        return False


def validate_value_range(
    data: xr.DataArray,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    exclude_nodata: bool = True,
    nodata_value: float = -9999.0,
) -> bool:
    """Validate value range of DataArray.
    
    Args:
        data: DataArray to validate
        min_value: Minimum expected value
        max_value: Maximum expected value
        exclude_nodata: Whether to exclude nodata values from validation
        nodata_value: Nodata value to exclude
        
    Returns:
        True if valid, False otherwise
    """
    try:
        # Get valid values
        if exclude_nodata:
            valid_data = data.where(data != nodata_value, drop=True)
        else:
            valid_data = data
        
        if valid_data.size == 0:
            logger.warning("No valid data found for range validation")
            return True
        
        # Check minimum value
        if min_value is not None:
            actual_min = float(valid_data.min())
            if actual_min < min_value:
                logger.error(f"Value below minimum: {actual_min} < {min_value}")
                return False
        
        # Check maximum value
        if max_value is not None:
            actual_max = float(valid_data.max())
            if actual_max > max_value:
                logger.error(f"Value above maximum: {actual_max} > {max_value}")
                return False
        
        return True
        
    except Exception as e:
        logger.error(f"Value range validation error: {e}")
        return False


def validate_statistics(
    data: xr.DataArray,
    expected_stats: Dict[str, float],
    tolerance: float = 1e-6,
    exclude_nodata: bool = True,
    nodata_value: float = -9999.0,
) -> bool:
    """Validate statistical properties of DataArray.
    
    Args:
        data: DataArray to validate
        expected_stats: Expected statistics (mean, std, min, max, etc.)
        tolerance: Tolerance for floating point comparison
        exclude_nodata: Whether to exclude nodata values
        nodata_value: Nodata value to exclude
        
    Returns:
        True if valid, False otherwise
    """
    try:
        # Get valid values
        if exclude_nodata:
            valid_data = data.where(data != nodata_value, drop=True)
        else:
            valid_data = data
        
        if valid_data.size == 0:
            logger.warning("No valid data found for statistics validation")
            return True
        
        # Calculate actual statistics
        actual_stats = {
            "mean": float(valid_data.mean()),
            "std": float(valid_data.std()),
            "min": float(valid_data.min()),
            "max": float(valid_data.max()),
            "median": float(valid_data.median()),
        }
        
        # Compare with expected statistics
        for stat_name, expected_value in expected_stats.items():
            if stat_name in actual_stats:
                actual_value = actual_stats[stat_name]
                if abs(actual_value - expected_value) > tolerance:
                    logger.error(f"{stat_name} mismatch: expected {expected_value}, got {actual_value}")
                    return False
        
        return True
        
    except Exception as e:
        logger.error(f"Statistics validation error: {e}")
        return False


def validate_uhi_values(
    data: xr.DataArray,
    min_uhi: float = -10.0,
    max_uhi: float = 15.0,
    exclude_nodata: bool = True,
    nodata_value: float = -9999.0,
) -> bool:
    """Validate UHI values are within reasonable range.
    
    Args:
        data: UHI DataArray to validate
        min_uhi: Minimum expected UHI value (°C)
        max_uhi: Maximum expected UHI value (°C)
        exclude_nodata: Whether to exclude nodata values
        nodata_value: Nodata value to exclude
        
    Returns:
        True if valid, False otherwise
    """
    return validate_value_range(
        data, min_uhi, max_uhi, exclude_nodata, nodata_value
    )


def validate_ndvi_values(
    data: xr.DataArray,
    min_ndvi: float = -1.0,
    max_ndvi: float = 1.0,
    exclude_nodata: bool = True,
    nodata_value: float = -9999.0,
) -> bool:
    """Validate NDVI values are within reasonable range.
    
    Args:
        data: NDVI DataArray to validate
        min_ndvi: Minimum expected NDVI value
        max_ndvi: Maximum expected NDVI value
        exclude_nodata: Whether to exclude nodata values
        nodata_value: Nodata value to exclude
        
    Returns:
        True if valid, False otherwise
    """
    return validate_value_range(
        data, min_ndvi, max_ndvi, exclude_nodata, nodata_value
    )


def validate_lst_values(
    data: xr.DataArray,
    min_lst: float = 200.0,  # Kelvin
    max_lst: float = 350.0,  # Kelvin
    exclude_nodata: bool = True,
    nodata_value: float = -9999.0,
) -> bool:
    """Validate Land Surface Temperature values are within reasonable range.
    
    Args:
        data: LST DataArray to validate
        min_lst: Minimum expected LST value (Kelvin)
        max_lst: Maximum expected LST value (Kelvin)
        exclude_nodata: Whether to exclude nodata values
        nodata_value: Nodata value to exclude
        
    Returns:
        True if valid, False otherwise
    """
    return validate_value_range(
        data, min_lst, max_lst, exclude_nodata, nodata_value
    )


def check_data_quality(
    data: xr.DataArray,
    quality_threshold: float = 0.8,
    exclude_nodata: bool = True,
    nodata_value: float = -9999.0,
) -> Dict[str, Any]:
    """Check data quality metrics.
    
    Args:
        data: DataArray to check
        quality_threshold: Minimum quality threshold
        exclude_nodata: Whether to exclude nodata values
        nodata_value: Nodata value to exclude
        
    Returns:
        Dictionary with quality metrics
    """
    try:
        total_pixels = data.size
        
        if exclude_nodata:
            valid_pixels = int((data != nodata_value).sum())
        else:
            valid_pixels = int((~data.isnull()).sum())
        
        quality_ratio = valid_pixels / total_pixels
        is_acceptable = quality_ratio >= quality_threshold
        
        quality_metrics = {
            "total_pixels": total_pixels,
            "valid_pixels": valid_pixels,
            "quality_ratio": quality_ratio,
            "is_acceptable": is_acceptable,
            "missing_ratio": 1.0 - quality_ratio,
        }
        
        if not is_acceptable:
            logger.warning(f"Data quality below threshold: {quality_ratio:.2%} < {quality_threshold:.2%}")
        
        return quality_metrics
        
    except Exception as e:
        logger.error(f"Data quality check error: {e}")
        return {
            "total_pixels": 0,
            "valid_pixels": 0,
            "quality_ratio": 0.0,
            "is_acceptable": False,
            "missing_ratio": 1.0,
        }
