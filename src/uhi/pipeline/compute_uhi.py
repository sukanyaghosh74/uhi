"""UHI computation pipeline."""

import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Union

import xarray as xr
from scipy import ndimage

from ..config import config
from ..utils.io import load_geotiff, save_geotiff
from ..utils.logging import get_logger
from ..utils.validate import validate_uhi_values

logger = get_logger(__name__)


class UHIComputer:
    """Urban Heat Island computation processor."""
    
    def __init__(self):
        """Initialize UHI computer."""
        self.r_km = config.R_KM
        self.nodata_value = -9999.0
    
    def compute_rural_mean_lst(
        self,
        lst: xr.DataArray,
        rural_mask: xr.DataArray,
        r_km: Optional[float] = None,
    ) -> xr.DataArray:
        """Compute mean rural LST within radius R.
        
        Args:
            lst: Land surface temperature data
            rural_mask: Binary rural mask
            r_km: Radius in kilometers (defaults to config value)
            
        Returns:
            Mean rural LST DataArray
        """
        r_km = r_km or self.r_km
        
        # Convert radius to pixels (approximate)
        # This is a simplified approach - in practice you'd use proper geodetic calculations
        pixel_size = abs(lst.rio.resolution()[0])  # meters
        r_pixels = int(r_km * 1000 / pixel_size)
        
        # Create rural LST data (set non-rural to NaN)
        rural_lst = lst.where(rural_mask == 1)
        
        # Compute sliding window mean
        # Use scipy's uniform filter for efficiency
        rural_mean = ndimage.uniform_filter(
            rural_lst.values,
            size=2 * r_pixels + 1,
            mode='constant',
            cval=np.nan
        )
        
        # Create DataArray
        rural_mean_da = xr.DataArray(
            rural_mean,
            coords=lst.coords,
            dims=lst.dims,
            attrs={
                "long_name": "Mean Rural LST",
                "units": "Celsius",
                "description": f"Mean rural LST within {r_km}km radius",
            }
        )
        
        return rural_mean_da
    
    def compute_uhi(
        self,
        lst: xr.DataArray,
        urban_mask: xr.DataArray,
        rural_mask: xr.DataArray,
        r_km: Optional[float] = None,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Compute Urban Heat Island intensity.
        
        Args:
            lst: Land surface temperature data
            urban_mask: Binary urban mask
            rural_mask: Binary rural mask
            r_km: Radius in kilometers (defaults to config value)
            output_path: Optional output path
            
        Returns:
            UHI intensity DataArray
        """
        # Compute mean rural LST
        rural_mean = self.compute_rural_mean_lst(lst, rural_mask, r_km)
        
        # Compute UHI: LST_urban - mean(LST_rural)
        uhi = lst - rural_mean
        
        # Apply urban mask (only compute UHI for urban pixels)
        uhi = uhi.where(urban_mask == 1, self.nodata_value)
        
        # Add metadata
        uhi.attrs.update({
            "long_name": "Urban Heat Island Intensity",
            "units": "Celsius",
            "description": f"UHI = LST_urban - mean(LST_rural within {r_km or self.r_km}km)",
            "nodata": self.nodata_value,
        })
        
        # Validate UHI values
        if not validate_uhi_values(uhi):
            logger.warning("UHI values outside expected range")
        
        # Save if output path provided
        if output_path:
            save_geotiff(uhi, output_path)
            logger.info(f"Saved UHI to {output_path}")
        
        return uhi
    
    def compute_uhi_statistics(
        self,
        uhi: xr.DataArray,
        urban_mask: Optional[xr.DataArray] = None,
    ) -> dict:
        """Compute UHI statistics.
        
        Args:
            uhi: UHI intensity DataArray
            urban_mask: Optional urban mask for validation
            
        Returns:
            Dictionary of UHI statistics
        """
        # Get valid UHI values (exclude nodata)
        valid_uhi = uhi.where(uhi != self.nodata_value)
        
        if urban_mask is not None:
            # Only consider urban pixels
            valid_uhi = valid_uhi.where(urban_mask == 1)
        
        # Calculate statistics
        stats = {
            "mean": float(valid_uhi.mean()),
            "std": float(valid_uhi.std()),
            "min": float(valid_uhi.min()),
            "max": float(valid_uhi.max()),
            "median": float(valid_uhi.median()),
            "urban_pixels": int((valid_uhi != self.nodata_value).sum()),
            "total_pixels": int(valid_uhi.size),
        }
        
        return stats
    
    def process_uhi_pipeline(
        self,
        lst_path: Union[str, Path],
        urban_mask_path: Union[str, Path],
        rural_mask_path: Union[str, Path],
        output_path: Union[str, Path],
        r_km: Optional[float] = None,
    ) -> dict:
        """Process UHI computation pipeline.
        
        Args:
            lst_path: Land surface temperature file path
            urban_mask_path: Urban mask file path
            rural_mask_path: Rural mask file path
            output_path: Output UHI file path
            r_km: Radius in kilometers (defaults to config value)
            
        Returns:
            Dictionary with UHI data and statistics
        """
        # Load data
        lst = load_geotiff(lst_path)
        urban_mask = load_geotiff(urban_mask_path)
        rural_mask = load_geotiff(rural_mask_path)
        
        # Compute UHI
        uhi = self.compute_uhi(lst, urban_mask, rural_mask, r_km, output_path)
        
        # Compute statistics
        stats = self.compute_uhi_statistics(uhi, urban_mask)
        
        return {
            "uhi": uhi,
            "statistics": stats,
        }


def compute_global_uhi(
    lst_path: Union[str, Path],
    urban_mask_path: Union[str, Path],
    rural_mask_path: Union[str, Path],
    output_path: Union[str, Path],
    r_km: Optional[float] = None,
) -> dict:
    """Compute global UHI map.
    
    Args:
        lst_path: Land surface temperature file path
        urban_mask_path: Urban mask file path
        rural_mask_path: Rural mask file path
        output_path: Output UHI file path
        r_km: Radius in kilometers (defaults to config value)
        
    Returns:
        Dictionary with UHI data and statistics
    """
    computer = UHIComputer()
    return computer.process_uhi_pipeline(
        lst_path, urban_mask_path, rural_mask_path, output_path, r_km
    )


def compute_aoi_uhi(
    lst_path: Union[str, Path],
    urban_mask_path: Union[str, Path],
    rural_mask_path: Union[str, Path],
    output_path: Union[str, Path],
    r_km: Optional[float] = None,
) -> dict:
    """Compute UHI for area of interest.
    
    Args:
        lst_path: Land surface temperature file path
        urban_mask_path: Urban mask file path
        rural_mask_path: Rural mask file path
        output_path: Output UHI file path
        r_km: Radius in kilometers (defaults to config value)
        
    Returns:
        Dictionary with UHI data and statistics
    """
    computer = UHIComputer()
    return computer.process_uhi_pipeline(
        lst_path, urban_mask_path, rural_mask_path, output_path, r_km
    )
