"""Local data ingestion for UHI project (fallback when GEE not available)."""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import planetary_computer as pc
import pystac
import pystac_client
import requests
import xarray as xr
from pystac_client import Client
from rasterio.warp import calculate_default_transform, reproject, Resampling

from ..config import config
from ..utils.io import save_geotiff
from ..utils.logging import get_logger

logger = get_logger(__name__)


class LocalDataCollector:
    """Local data collector for fallback data sources."""
    
    def __init__(self):
        """Initialize local data collector."""
        self.cache_dir = config.CACHE_DIR
        self.cache_dir.mkdir(exist_ok=True)
        
        # Set up Planetary Computer client
        if config.PLANETARY_COMPUTER_SAS_TOKEN:
            pc.settings.set_sas_token(config.PLANETARY_COMPUTER_SAS_TOKEN)
        
        self.stac_client = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
    
    def download_landsat_data(
        self,
        aoi_bounds: Tuple[float, float, float, float],
        start_date: str,
        end_date: str,
        max_cloud_cover: float = 20.0,
    ) -> List[Path]:
        """Download Landsat data from AWS Open Data.
        
        Args:
            aoi_bounds: Area of interest bounds (minx, miny, maxx, maxy)
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            max_cloud_cover: Maximum cloud cover percentage
            
        Returns:
            List of downloaded file paths
        """
        minx, miny, maxx, maxy = aoi_bounds
        
        # Search for Landsat 8/9 data
        search = self.stac_client.search(
            collections=["landsat-c2-l2"],
            bbox=[minx, miny, maxx, maxy],
            datetime=f"{start_date}/{end_date}",
            query={
                "eo:cloud_cover": {"lte": max_cloud_cover}
            }
        )
        
        downloaded_files = []
        
        for item in search.items():
            try:
                # Get surface reflectance bands
                sr_asset = item.assets.get("surface-reflectance")
                if not sr_asset:
                    continue
                
                # Download to cache
                filename = f"landsat_{item.id}.tif"
                filepath = self.cache_dir / filename
                
                if not filepath.exists():
                    # Download using planetary computer
                    data = pc.sign(item.assets["surface-reflectance"])
                    with xr.open_dataset(data, engine="rasterio") as ds:
                        ds.to_netcdf(filepath)
                
                downloaded_files.append(filepath)
                logger.info(f"Downloaded Landsat data: {filename}")
                
            except Exception as e:
                logger.error(f"Failed to download Landsat item {item.id}: {e}")
                continue
        
        return downloaded_files
    
    def download_modis_data(
        self,
        aoi_bounds: Tuple[float, float, float, float],
        start_date: str,
        end_date: str,
        product: str = "MOD11A2",
    ) -> List[Path]:
        """Download MODIS data from LP DAAC.
        
        Args:
            aoi_bounds: Area of interest bounds (minx, miny, maxx, maxy)
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            product: MODIS product name
            
        Returns:
            List of downloaded file paths
        """
        minx, miny, maxx, maxy = aoi_bounds
        
        # Search for MODIS data
        search = self.stac_client.search(
            collections=[f"modis-{product.lower()}"],
            bbox=[minx, miny, maxx, maxy],
            datetime=f"{start_date}/{end_date}",
        )
        
        downloaded_files = []
        
        for item in search.items():
            try:
                # Get LST band
                lst_asset = item.assets.get("lst_day_1km")
                if not lst_asset:
                    continue
                
                # Download to cache
                filename = f"modis_{item.id}.tif"
                filepath = self.cache_dir / filename
                
                if not filepath.exists():
                    # Download using planetary computer
                    data = pc.sign(item.assets["lst_day_1km"])
                    with xr.open_dataset(data, engine="rasterio") as ds:
                        ds.to_netcdf(filepath)
                
                downloaded_files.append(filepath)
                logger.info(f"Downloaded MODIS data: {filename}")
                
            except Exception as e:
                logger.error(f"Failed to download MODIS item {item.id}: {e}")
                continue
        
        return downloaded_files
    
    def download_worldcover_data(
        self,
        aoi_bounds: Tuple[float, float, float, float],
    ) -> Optional[Path]:
        """Download ESA WorldCover data.
        
        Args:
            aoi_bounds: Area of interest bounds (minx, miny, maxx, maxy)
            
        Returns:
            Downloaded file path or None
        """
        minx, miny, maxx, maxy = aoi_bounds
        
        # Search for WorldCover data
        search = self.stac_client.search(
            collections=["esa-worldcover"],
            bbox=[minx, miny, maxx, maxy],
        )
        
        for item in search.items():
            try:
                # Get map asset
                map_asset = item.assets.get("map")
                if not map_asset:
                    continue
                
                # Download to cache
                filename = f"worldcover_{item.id}.tif"
                filepath = self.cache_dir / filename
                
                if not filepath.exists():
                    # Download using planetary computer
                    data = pc.sign(item.assets["map"])
                    with xr.open_dataset(data, engine="rasterio") as ds:
                        ds.to_netcdf(filepath)
                
                logger.info(f"Downloaded WorldCover data: {filename}")
                return filepath
                
            except Exception as e:
                logger.error(f"Failed to download WorldCover item {item.id}: {e}")
                continue
        
        return None
    
    def download_srtm_data(
        self,
        aoi_bounds: Tuple[float, float, float, float],
    ) -> Optional[Path]:
        """Download SRTM elevation data.
        
        Args:
            aoi_bounds: Area of interest bounds (minx, miny, maxx, maxy)
            
        Returns:
            Downloaded file path or None
        """
        minx, miny, maxx, maxy = aoi_bounds
        
        # Search for SRTM data
        search = self.stac_client.search(
            collections=["srtm"],
            bbox=[minx, miny, maxx, maxy],
        )
        
        for item in search.items():
            try:
                # Get elevation asset
                elevation_asset = item.assets.get("elevation")
                if not elevation_asset:
                    continue
                
                # Download to cache
                filename = f"srtm_{item.id}.tif"
                filepath = self.cache_dir / filename
                
                if not filepath.exists():
                    # Download using planetary computer
                    data = pc.sign(item.assets["elevation"])
                    with xr.open_dataset(data, engine="rasterio") as ds:
                        ds.to_netcdf(filepath)
                
                logger.info(f"Downloaded SRTM data: {filename}")
                return filepath
                
            except Exception as e:
                logger.error(f"Failed to download SRTM item {item.id}: {e}")
                continue
        
        return None
    
    def download_population_data(
        self,
        aoi_bounds: Tuple[float, float, float, float],
    ) -> Optional[Path]:
        """Download WorldPop population data.
        
        Args:
            aoi_bounds: Area of interest bounds (minx, miny, maxx, maxy)
            
        Returns:
            Downloaded file path or None
        """
        minx, miny, maxx, maxy = aoi_bounds
        
        # Search for WorldPop data
        search = self.stac_client.search(
            collections=["worldpop"],
            bbox=[minx, miny, maxx, maxy],
        )
        
        for item in search.items():
            try:
                # Get population asset
                population_asset = item.assets.get("population")
                if not population_asset:
                    continue
                
                # Download to cache
                filename = f"worldpop_{item.id}.tif"
                filepath = self.cache_dir / filename
                
                if not filepath.exists():
                    # Download using planetary computer
                    data = pc.sign(item.assets["population"])
                    with xr.open_dataset(data, engine="rasterio") as ds:
                        ds.to_netcdf(filepath)
                
                logger.info(f"Downloaded WorldPop data: {filename}")
                return filepath
                
            except Exception as e:
                logger.error(f"Failed to download WorldPop item {item.id}: {e}")
                continue
        
        return None
    
    def process_landsat_lst(
        self,
        landsat_files: List[Path],
        output_path: Path,
        aoi_bounds: Optional[Tuple[float, float, float, float]] = None,
    ) -> None:
        """Process Landsat data to extract LST.
        
        Args:
            landsat_files: List of Landsat file paths
            output_path: Output LST file path
            aoi_bounds: Area of interest bounds for clipping
        """
        if not landsat_files:
            logger.warning("No Landsat files provided for LST processing")
            return
        
        # Load and process first file (simplified)
        # In a real implementation, you would implement proper LST calculation
        # using the split-window algorithm with thermal bands
        
        with xr.open_dataset(landsat_files[0]) as ds:
            # For now, use a simple approach with surface reflectance
            # This is a placeholder - real LST calculation requires thermal bands
            if "red" in ds and "nir" in ds:
                # Calculate a simple index as placeholder
                red = ds["red"]
                nir = ds["nir"]
                lst_placeholder = (nir - red) / (nir + red) * 50 + 20  # Placeholder LST
                
                # Save as LST
                lst_placeholder.rio.to_raster(output_path)
                logger.info(f"Processed Landsat LST to {output_path}")
            else:
                logger.error("Required bands not found in Landsat data")
    
    def process_modis_lst(
        self,
        modis_files: List[Path],
        output_path: Path,
        aoi_bounds: Optional[Tuple[float, float, float, float]] = None,
    ) -> None:
        """Process MODIS data to extract LST.
        
        Args:
            modis_files: List of MODIS file paths
            output_path: Output LST file path
            aoi_bounds: Area of interest bounds for clipping
        """
        if not modis_files:
            logger.warning("No MODIS files provided for LST processing")
            return
        
        # Load and process first file
        with xr.open_dataset(modis_files[0]) as ds:
            # Extract LST band and convert to Celsius
            if "lst_day_1km" in ds:
                lst_kelvin = ds["lst_day_1km"]
                lst_celsius = lst_kelvin * 0.02 - 273.15  # Convert to Celsius
                
                # Clip to AOI if provided
                if aoi_bounds:
                    minx, miny, maxx, maxy = aoi_bounds
                    lst_celsius = lst_celsius.sel(
                        x=slice(minx, maxx),
                        y=slice(miny, maxy)
                    )
                
                # Save
                lst_celsius.rio.to_raster(output_path)
                logger.info(f"Processed MODIS LST to {output_path}")
            else:
                logger.error("LST band not found in MODIS data")
    
    def process_ndvi(
        self,
        landsat_files: List[Path],
        output_path: Path,
        aoi_bounds: Optional[Tuple[float, float, float, float]] = None,
    ) -> None:
        """Process Landsat data to calculate NDVI.
        
        Args:
            landsat_files: List of Landsat file paths
            output_path: Output NDVI file path
            aoi_bounds: Area of interest bounds for clipping
        """
        if not landsat_files:
            logger.warning("No Landsat files provided for NDVI processing")
            return
        
        # Load and process first file
        with xr.open_dataset(landsat_files[0]) as ds:
            # Calculate NDVI
            if "red" in ds and "nir" in ds:
                red = ds["red"]
                nir = ds["nir"]
                ndvi = (nir - red) / (nir + red)
                
                # Clip to AOI if provided
                if aoi_bounds:
                    minx, miny, maxx, maxy = aoi_bounds
                    ndvi = ndvi.sel(
                        x=slice(minx, maxx),
                        y=slice(miny, maxy)
                    )
                
                # Save
                ndvi.rio.to_raster(output_path)
                logger.info(f"Processed NDVI to {output_path}")
            else:
                logger.error("Required bands not found in Landsat data")
    
    def get_aoi_data_local(
        self,
        aoi_bounds: Tuple[float, float, float, float],
        start_date: str,
        end_date: str,
        resolution: int = 30,
    ) -> Dict[str, Path]:
        """Get all required data for AOI analysis using local sources.
        
        Args:
            aoi_bounds: Area of interest bounds (minx, miny, maxx, maxy)
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            resolution: Target resolution in meters
            
        Returns:
            Dictionary of data file paths
        """
        data_files = {}
        
        # Download Landsat data
        landsat_files = self.download_landsat_data(aoi_bounds, start_date, end_date)
        if landsat_files:
            # Process LST
            lst_path = self.cache_dir / "lst_local.tif"
            self.process_landsat_lst(landsat_files, lst_path, aoi_bounds)
            data_files["lst"] = lst_path
            
            # Process NDVI
            ndvi_path = self.cache_dir / "ndvi_local.tif"
            self.process_ndvi(landsat_files, ndvi_path, aoi_bounds)
            data_files["ndvi"] = ndvi_path
        
        # Download MODIS data as backup
        modis_files = self.download_modis_data(aoi_bounds, start_date, end_date)
        if modis_files and "lst" not in data_files:
            lst_path = self.cache_dir / "lst_modis_local.tif"
            self.process_modis_lst(modis_files, lst_path, aoi_bounds)
            data_files["lst"] = lst_path
        
        # Download WorldCover
        worldcover_path = self.download_worldcover_data(aoi_bounds)
        if worldcover_path:
            data_files["land_cover"] = worldcover_path
        
        # Download SRTM
        srtm_path = self.download_srtm_data(aoi_bounds)
        if srtm_path:
            data_files["elevation"] = srtm_path
        
        # Download WorldPop
        population_path = self.download_population_data(aoi_bounds)
        if population_path:
            data_files["population"] = population_path
        
        return data_files


def create_delhi_bounds() -> Tuple[float, float, float, float]:
    """Create Delhi bounding box for testing.
    
    Returns:
        Delhi bounds (minx, miny, maxx, maxy)
    """
    return (76.8, 28.4, 77.4, 28.9)  # minLon, minLat, maxLon, maxLat


def create_global_bounds() -> Tuple[float, float, float, float]:
    """Create global bounding box.
    
    Returns:
        Global bounds (minx, miny, maxx, maxy)
    """
    return (-180, -90, 180, 90)  # minLon, minLat, maxLon, maxLat
