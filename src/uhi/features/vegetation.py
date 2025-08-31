"""Vegetation feature extraction for UHI project."""

import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Union

import xarray as xr

from ..config import config
from ..utils.geoutils import resample_to_grid
from ..utils.io import load_geotiff, save_geotiff
from ..utils.logging import get_logger
from ..utils.validate import validate_ndvi_values

logger = get_logger(__name__)


class VegetationFeatures:
    """Vegetation feature extraction and processing."""
    
    def __init__(self):
        """Initialize vegetation features processor."""
        self.ndvi_threshold = config.RURAL_NDVI_THRESHOLD
    
    def calculate_ndvi(
        self,
        nir_band: xr.DataArray,
        red_band: xr.DataArray,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Calculate Normalized Difference Vegetation Index (NDVI).
        
        Args:
            nir_band: Near-infrared band data
            red_band: Red band data
            output_path: Optional output file path
            
        Returns:
            NDVI DataArray
        """
        # Calculate NDVI
        ndvi = (nir_band - red_band) / (nir_band + red_band)
        
        # Add metadata
        ndvi.attrs.update({
            "long_name": "Normalized Difference Vegetation Index",
            "units": "dimensionless",
            "valid_range": [-1.0, 1.0],
            "description": "NDVI calculated from NIR and Red bands",
        })
        
        # Validate NDVI values
        if not validate_ndvi_values(ndvi):
            logger.warning("NDVI values outside expected range")
        
        # Save if output path provided
        if output_path:
            save_geotiff(ndvi, output_path)
            logger.info(f"Saved NDVI to {output_path}")
        
        return ndvi
    
    def calculate_ndwi(
        self,
        nir_band: xr.DataArray,
        swir_band: xr.DataArray,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Calculate Normalized Difference Water Index (NDWI).
        
        Args:
            nir_band: Near-infrared band data
            swir_band: Short-wave infrared band data
            output_path: Optional output file path
            
        Returns:
            NDWI DataArray
        """
        # Calculate NDWI
        ndwi = (nir_band - swir_band) / (nir_band + swir_band)
        
        # Add metadata
        ndwi.attrs.update({
            "long_name": "Normalized Difference Water Index",
            "units": "dimensionless",
            "valid_range": [-1.0, 1.0],
            "description": "NDWI calculated from NIR and SWIR bands",
        })
        
        # Save if output path provided
        if output_path:
            save_geotiff(ndwi, output_path)
            logger.info(f"Saved NDWI to {output_path}")
        
        return ndwi
    
    def calculate_evi(
        self,
        nir_band: xr.DataArray,
        red_band: xr.DataArray,
        blue_band: xr.DataArray,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Calculate Enhanced Vegetation Index (EVI).
        
        Args:
            nir_band: Near-infrared band data
            red_band: Red band data
            blue_band: Blue band data
            output_path: Optional output path
            
        Returns:
            EVI DataArray
        """
        # Calculate EVI
        evi = 2.5 * (nir_band - red_band) / (nir_band + 6 * red_band - 7.5 * blue_band + 1)
        
        # Add metadata
        evi.attrs.update({
            "long_name": "Enhanced Vegetation Index",
            "units": "dimensionless",
            "valid_range": [-1.0, 1.0],
            "description": "EVI calculated from NIR, Red, and Blue bands",
        })
        
        # Save if output path provided
        if output_path:
            save_geotiff(evi, output_path)
            logger.info(f"Saved EVI to {output_path}")
        
        return evi
    
    def calculate_savi(
        self,
        nir_band: xr.DataArray,
        red_band: xr.DataArray,
        l_factor: float = 0.5,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Calculate Soil-Adjusted Vegetation Index (SAVI).
        
        Args:
            nir_band: Near-infrared band data
            red_band: Red band data
            l_factor: Soil brightness correction factor
            output_path: Optional output path
            
        Returns:
            SAVI DataArray
        """
        # Calculate SAVI
        savi = (1 + l_factor) * (nir_band - red_band) / (nir_band + red_band + l_factor)
        
        # Add metadata
        savi.attrs.update({
            "long_name": "Soil-Adjusted Vegetation Index",
            "units": "dimensionless",
            "valid_range": [-1.0, 1.0],
            "description": f"SAVI calculated with L-factor={l_factor}",
        })
        
        # Save if output path provided
        if output_path:
            save_geotiff(savi, output_path)
            logger.info(f"Saved SAVI to {output_path}")
        
        return savi
    
    def create_vegetation_mask(
        self,
        ndvi: xr.DataArray,
        threshold: Optional[float] = None,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Create vegetation mask based on NDVI threshold.
        
        Args:
            ndvi: NDVI DataArray
            threshold: NDVI threshold (defaults to config value)
            output_path: Optional output path
            
        Returns:
            Binary vegetation mask
        """
        threshold = threshold or self.ndvi_threshold
        
        # Create binary mask
        vegetation_mask = (ndvi >= threshold).astype(np.uint8)
        
        # Add metadata
        vegetation_mask.attrs.update({
            "long_name": "Vegetation Mask",
            "units": "binary",
            "description": f"Vegetation mask based on NDVI >= {threshold}",
        })
        
        # Save if output path provided
        if output_path:
            save_geotiff(vegetation_mask, output_path)
            logger.info(f"Saved vegetation mask to {output_path}")
        
        return vegetation_mask
    
    def create_water_mask(
        self,
        ndwi: xr.DataArray,
        threshold: float = 0.0,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Create water mask based on NDWI threshold.
        
        Args:
            ndwi: NDWI DataArray
            threshold: NDWI threshold
            output_path: Optional output path
            
        Returns:
            Binary water mask
        """
        # Create binary mask
        water_mask = (ndwi >= threshold).astype(np.uint8)
        
        # Add metadata
        water_mask.attrs.update({
            "long_name": "Water Mask",
            "units": "binary",
            "description": f"Water mask based on NDWI >= {threshold}",
        })
        
        # Save if output path provided
        if output_path:
            save_geotiff(water_mask, output_path)
            logger.info(f"Saved water mask to {output_path}")
        
        return water_mask
    
    def resample_vegetation_data(
        self,
        data: xr.DataArray,
        target_resolution: int,
        method: str = "bilinear",
    ) -> xr.DataArray:
        """Resample vegetation data to target resolution.
        
        Args:
            data: Input vegetation data
            target_resolution: Target resolution in meters
            method: Resampling method
            
        Returns:
            Resampled vegetation data
        """
        # Get current resolution
        current_res = data.rio.resolution()
        current_res_m = abs(current_res[0])  # Assume square pixels
        
        if current_res_m == target_resolution:
            return data
        
        # Resample to target resolution
        resampled = data.rio.reproject(
            dst_crs=data.rio.crs,
            resolution=target_resolution,
            resampling=method,
        )
        
        logger.info(f"Resampled vegetation data from {current_res_m}m to {target_resolution}m")
        
        return resampled
    
    def calculate_vegetation_statistics(
        self,
        ndvi: xr.DataArray,
        mask: Optional[xr.DataArray] = None,
    ) -> dict:
        """Calculate vegetation statistics.
        
        Args:
            ndvi: NDVI DataArray
            mask: Optional mask to apply
            
        Returns:
            Dictionary of vegetation statistics
        """
        if mask is not None:
            ndvi_masked = ndvi.where(mask == 1)
        else:
            ndvi_masked = ndvi
        
        # Calculate statistics
        stats = {
            "mean": float(ndvi_masked.mean()),
            "std": float(ndvi_masked.std()),
            "min": float(ndvi_masked.min()),
            "max": float(ndvi_masked.max()),
            "median": float(ndvi_masked.median()),
            "vegetation_fraction": float((ndvi_masked >= self.ndvi_threshold).sum() / ndvi_masked.size),
        }
        
        return stats
    
    def process_vegetation_features(
        self,
        nir_band: xr.DataArray,
        red_band: xr.DataArray,
        swir_band: Optional[xr.DataArray] = None,
        blue_band: Optional[xr.DataArray] = None,
        target_resolution: Optional[int] = None,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> dict:
        """Process all vegetation features.
        
        Args:
            nir_band: Near-infrared band data
            red_band: Red band data
            swir_band: Optional short-wave infrared band data
            blue_band: Optional blue band data
            target_resolution: Optional target resolution
            output_dir: Optional output directory
            
        Returns:
            Dictionary of vegetation features
        """
        features = {}
        
        # Calculate NDVI
        ndvi = self.calculate_ndvi(nir_band, red_band)
        features["ndvi"] = ndvi
        
        # Calculate NDWI if SWIR available
        if swir_band is not None:
            ndwi = self.calculate_ndwi(nir_band, swir_band)
            features["ndwi"] = ndwi
            
            # Create water mask
            water_mask = self.create_water_mask(ndwi)
            features["water_mask"] = water_mask
        
        # Calculate EVI if blue band available
        if blue_band is not None:
            evi = self.calculate_evi(nir_band, red_band, blue_band)
            features["evi"] = evi
        
        # Calculate SAVI
        savi = self.calculate_savi(nir_band, red_band)
        features["savi"] = savi
        
        # Create vegetation mask
        vegetation_mask = self.create_vegetation_mask(ndvi)
        features["vegetation_mask"] = vegetation_mask
        
        # Resample if target resolution specified
        if target_resolution:
            for name, feature in features.items():
                features[name] = self.resample_vegetation_data(feature, target_resolution)
        
        # Save features if output directory specified
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(exist_ok=True)
            
            for name, feature in features.items():
                output_path = output_dir / f"{name}.tif"
                save_geotiff(feature, output_path)
        
        # Calculate statistics
        features["statistics"] = self.calculate_vegetation_statistics(ndvi, vegetation_mask)
        
        return features


def load_vegetation_data(
    filepath: Union[str, Path],
    band_names: Optional[dict] = None,
) -> dict:
    """Load vegetation data from file.
    
    Args:
        filepath: Input file path
        band_names: Optional mapping of band names
        
    Returns:
        Dictionary of band data
    """
    data = load_geotiff(filepath)
    
    # Default band names for common sensors
    default_bands = {
        "landsat8": {
            "blue": "SR_B2",
            "green": "SR_B3", 
            "red": "SR_B4",
            "nir": "SR_B5",
            "swir1": "SR_B6",
            "swir2": "SR_B7",
        },
        "sentinel2": {
            "blue": "B2",
            "green": "B3",
            "red": "B4", 
            "nir": "B8",
            "swir1": "B11",
            "swir2": "B12",
        }
    }
    
    if band_names is None:
        # Try to detect sensor type from data
        if "SR_B" in str(data.coords):
            band_names = default_bands["landsat8"]
        elif "B" in str(data.coords):
            band_names = default_bands["sentinel2"]
        else:
            band_names = {}
    
    bands = {}
    for name, band_id in band_names.items():
        if band_id in data.coords:
            bands[name] = data.sel(band=band_id)
    
    return bands
