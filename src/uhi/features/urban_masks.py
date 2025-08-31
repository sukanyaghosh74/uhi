"""Urban mask creation for UHI project."""

import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Union

import xarray as xr

from ..config import config
from ..utils.io import load_geotiff, save_geotiff
from ..utils.logging import get_logger
from ..utils.validate import validate_dataarray

logger = get_logger(__name__)


class UrbanMaskProcessor:
    """Urban mask processor for creating urban/rural classification."""
    
    def __init__(self):
        """Initialize urban mask processor."""
        self.impervious_threshold = config.URBAN_IMPERVIOUS_THRESHOLD
        self.ndvi_threshold = config.RURAL_NDVI_THRESHOLD
        self.desert_ndvi_threshold = config.DESERT_NDVI_THRESHOLD
        self.desert_population_threshold = config.DESERT_POPULATION_THRESHOLD
        self.desert_impervious_threshold = config.DESERT_IMPERVIOUS_THRESHOLD
    
    def create_urban_mask_from_impervious(
        self,
        impervious: xr.DataArray,
        threshold: Optional[float] = None,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Create urban mask from impervious surface data.
        
        Args:
            impervious: Impervious surface percentage data
            threshold: Impervious threshold (defaults to config value)
            output_path: Optional output path
            
        Returns:
            Binary urban mask
        """
        threshold = threshold or self.impervious_threshold
        
        # Create binary mask
        urban_mask = (impervious >= threshold).astype(np.uint8)
        
        # Add metadata
        urban_mask.attrs.update({
            "long_name": "Urban Mask (Impervious)",
            "units": "binary",
            "description": f"Urban mask based on impervious surface >= {threshold}",
        })
        
        # Save if output path provided
        if output_path:
            save_geotiff(urban_mask, output_path)
            logger.info(f"Saved urban mask to {output_path}")
        
        return urban_mask
    
    def create_urban_mask_from_land_cover(
        self,
        land_cover: xr.DataArray,
        urban_classes: Optional[list] = None,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Create urban mask from land cover classification.
        
        Args:
            land_cover: Land cover classification data
            urban_classes: List of urban class values (defaults to common values)
            output_path: Optional output path
            
        Returns:
            Binary urban mask
        """
        if urban_classes is None:
            # Default urban classes for common land cover products
            urban_classes = [50]  # Built-up area in ESA WorldCover
        
        # Create binary mask
        urban_mask = xr.zeros_like(land_cover, dtype=np.uint8)
        for class_value in urban_classes:
            urban_mask = urban_mask | (land_cover == class_value)
        
        # Add metadata
        urban_mask.attrs.update({
            "long_name": "Urban Mask (Land Cover)",
            "units": "binary",
            "description": f"Urban mask based on land cover classes {urban_classes}",
        })
        
        # Save if output path provided
        if output_path:
            save_geotiff(urban_mask, output_path)
            logger.info(f"Saved urban mask to {output_path}")
        
        return urban_mask
    
    def create_rural_mask(
        self,
        urban_mask: xr.DataArray,
        ndvi: xr.DataArray,
        water_mask: Optional[xr.DataArray] = None,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Create rural mask from urban mask and NDVI.
        
        Args:
            urban_mask: Binary urban mask
            ndvi: NDVI data
            water_mask: Optional water mask
            output_path: Optional output path
            
        Returns:
            Binary rural mask
        """
        # Rural = not urban AND NDVI >= threshold AND not water
        rural_mask = (~urban_mask.astype(bool)) & (ndvi >= self.ndvi_threshold)
        
        if water_mask is not None:
            rural_mask = rural_mask & (~water_mask.astype(bool))
        
        # Convert to uint8
        rural_mask = rural_mask.astype(np.uint8)
        
        # Add metadata
        rural_mask.attrs.update({
            "long_name": "Rural Mask",
            "units": "binary",
            "description": f"Rural mask: not urban AND NDVI >= {self.ndvi_threshold}",
        })
        
        # Save if output path provided
        if output_path:
            save_geotiff(rural_mask, output_path)
            logger.info(f"Saved rural mask to {output_path}")
        
        return rural_mask
    
    def create_desert_mask(
        self,
        land_cover: xr.DataArray,
        ndvi: xr.DataArray,
        population: Optional[xr.DataArray] = None,
        impervious: Optional[xr.DataArray] = None,
        barren_classes: Optional[list] = None,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Create desert mask to exclude from UHI computation.
        
        Args:
            land_cover: Land cover classification data
            ndvi: NDVI data
            population: Optional population density data
            impervious: Optional impervious surface data
            barren_classes: List of barren land cover class values
            output_path: Optional output path
            
        Returns:
            Binary desert mask
        """
        if barren_classes is None:
            # Default barren classes for common land cover products
            barren_classes = [60]  # Bare/sparse vegetation in ESA WorldCover
        
        # Create desert mask
        desert_mask = xr.zeros_like(land_cover, dtype=np.uint8)
        
        # Check land cover classes
        for class_value in barren_classes:
            desert_mask = desert_mask | (land_cover == class_value)
        
        # Apply additional criteria
        desert_mask = (
            desert_mask & 
            (ndvi < self.desert_ndvi_threshold)
        )
        
        if population is not None:
            desert_mask = desert_mask & (population < self.desert_population_threshold)
        
        if impervious is not None:
            desert_mask = desert_mask & (impervious < self.desert_impervious_threshold)
        
        # Add metadata
        desert_mask.attrs.update({
            "long_name": "Desert Mask",
            "units": "binary",
            "description": "Desert mask for UHI exclusion",
        })
        
        # Save if output path provided
        if output_path:
            save_geotiff(desert_mask, output_path)
            logger.info(f"Saved desert mask to {output_path}")
        
        return desert_mask
    
    def combine_urban_masks(
        self,
        impervious_mask: xr.DataArray,
        land_cover_mask: xr.DataArray,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Combine multiple urban masks using OR operation.
        
        Args:
            impervious_mask: Urban mask from impervious surface
            land_cover_mask: Urban mask from land cover
            output_path: Optional output path
            
        Returns:
            Combined binary urban mask
        """
        # Combine using OR operation
        combined_mask = (impervious_mask | land_cover_mask).astype(np.uint8)
        
        # Add metadata
        combined_mask.attrs.update({
            "long_name": "Combined Urban Mask",
            "units": "binary",
            "description": "Combined urban mask from impervious and land cover",
        })
        
        # Save if output path provided
        if output_path:
            save_geotiff(combined_mask, output_path)
            logger.info(f"Saved combined urban mask to {output_path}")
        
        return combined_mask
    
    def create_uhi_mask(
        self,
        urban_mask: xr.DataArray,
        rural_mask: xr.DataArray,
        desert_mask: Optional[xr.DataArray] = None,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Create UHI computation mask.
        
        Args:
            urban_mask: Binary urban mask
            rural_mask: Binary rural mask
            desert_mask: Optional desert mask
            output_path: Optional output path
            
        Returns:
            UHI computation mask (1=urban, 2=rural, 0=excluded)
        """
        # Initialize UHI mask
        uhi_mask = xr.zeros_like(urban_mask, dtype=np.uint8)
        
        # Set urban pixels
        uhi_mask = uhi_mask.where(~urban_mask.astype(bool), 1)
        
        # Set rural pixels
        uhi_mask = uhi_mask.where(~rural_mask.astype(bool), 2)
        
        # Exclude desert pixels if provided
        if desert_mask is not None:
            uhi_mask = uhi_mask.where(~desert_mask.astype(bool), 0)
        
        # Add metadata
        uhi_mask.attrs.update({
            "long_name": "UHI Computation Mask",
            "units": "categorical",
            "description": "UHI mask: 1=urban, 2=rural, 0=excluded",
            "valid_values": [0, 1, 2],
        })
        
        # Save if output path provided
        if output_path:
            save_geotiff(uhi_mask, output_path)
            logger.info(f"Saved UHI mask to {output_path}")
        
        return uhi_mask
    
    def calculate_urban_statistics(
        self,
        urban_mask: xr.DataArray,
        rural_mask: xr.DataArray,
        total_area: Optional[float] = None,
    ) -> dict:
        """Calculate urban/rural statistics.
        
        Args:
            urban_mask: Binary urban mask
            rural_mask: Binary rural mask
            total_area: Optional total area in km²
            
        Returns:
            Dictionary of urban statistics
        """
        # Count pixels
        urban_pixels = int(urban_mask.sum())
        rural_pixels = int(rural_mask.sum())
        total_pixels = int(urban_mask.size)
        
        # Calculate fractions
        urban_fraction = urban_pixels / total_pixels
        rural_fraction = rural_pixels / total_pixels
        
        stats = {
            "urban_pixels": urban_pixels,
            "rural_pixels": rural_pixels,
            "total_pixels": total_pixels,
            "urban_fraction": urban_fraction,
            "rural_fraction": rural_fraction,
            "urban_rural_ratio": urban_fraction / rural_fraction if rural_fraction > 0 else float('inf'),
        }
        
        # Add area information if provided
        if total_area is not None:
            stats.update({
                "total_area_km2": total_area,
                "urban_area_km2": total_area * urban_fraction,
                "rural_area_km2": total_area * rural_fraction,
            })
        
        return stats
    
    def process_urban_masks(
        self,
        impervious: xr.DataArray,
        land_cover: xr.DataArray,
        ndvi: xr.DataArray,
        population: Optional[xr.DataArray] = None,
        water_mask: Optional[xr.DataArray] = None,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> dict:
        """Process all urban masks.
        
        Args:
            impervious: Impervious surface data
            land_cover: Land cover classification data
            ndvi: NDVI data
            population: Optional population density data
            water_mask: Optional water mask
            output_dir: Optional output directory
            
        Returns:
            Dictionary of urban masks and statistics
        """
        masks = {}
        
        # Create urban masks
        impervious_mask = self.create_urban_mask_from_impervious(impervious)
        land_cover_mask = self.create_urban_mask_from_land_cover(land_cover)
        
        # Combine urban masks
        urban_mask = self.combine_urban_masks(impervious_mask, land_cover_mask)
        masks["urban_mask"] = urban_mask
        
        # Create rural mask
        rural_mask = self.create_rural_mask(urban_mask, ndvi, water_mask)
        masks["rural_mask"] = rural_mask
        
        # Create desert mask
        desert_mask = self.create_desert_mask(land_cover, ndvi, population, impervious)
        masks["desert_mask"] = desert_mask
        
        # Create UHI mask
        uhi_mask = self.create_uhi_mask(urban_mask, rural_mask, desert_mask)
        masks["uhi_mask"] = uhi_mask
        
        # Calculate statistics
        masks["statistics"] = self.calculate_urban_statistics(urban_mask, rural_mask)
        
        # Save masks if output directory specified
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(exist_ok=True)
            
            for name, mask in masks.items():
                if name != "statistics":
                    output_path = output_dir / f"{name}.tif"
                    save_geotiff(mask, output_path)
        
        return masks


def load_urban_data(
    impervious_path: Union[str, Path],
    land_cover_path: Union[str, Path],
    ndvi_path: Union[str, Path],
    population_path: Optional[Union[str, Path]] = None,
    water_mask_path: Optional[Union[str, Path]] = None,
) -> dict:
    """Load urban data from files.
    
    Args:
        impervious_path: Impervious surface file path
        land_cover_path: Land cover file path
        ndvi_path: NDVI file path
        population_path: Optional population file path
        water_mask_path: Optional water mask file path
        
    Returns:
        Dictionary of loaded data
    """
    data = {}
    
    # Load required data
    data["impervious"] = load_geotiff(impervious_path)
    data["land_cover"] = load_geotiff(land_cover_path)
    data["ndvi"] = load_geotiff(ndvi_path)
    
    # Load optional data
    if population_path:
        data["population"] = load_geotiff(population_path)
    
    if water_mask_path:
        data["water_mask"] = load_geotiff(water_mask_path)
    
    return data
