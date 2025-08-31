"""Google Earth Engine data ingestion for UHI project."""

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import ee
import geemap
import numpy as np
import xarray as xr
from geemap import ee_to_geotiff

from ..config import config
from ..utils.io import save_geotiff
from ..utils.logging import get_logger

logger = get_logger(__name__)


class GEEAuthenticator:
    """Google Earth Engine authenticator."""
    
    def __init__(self):
        """Initialize GEE authenticator."""
        self.authenticated = False
        
    def authenticate_service_account(self) -> bool:
        """Authenticate using service account credentials.
        
        Returns:
            True if authentication successful, False otherwise
        """
        try:
            if not config.GEE_SERVICE_ACCOUNT or not config.GEE_PRIVATE_KEY_PATH:
                logger.error("GEE service account credentials not configured")
                return False
            
            # Load private key
            with open(config.GEE_PRIVATE_KEY_PATH, "r") as f:
                private_key = json.load(f)
            
            # Authenticate
            credentials = ee.ServiceAccountCredentials(
                config.GEE_SERVICE_ACCOUNT,
                private_key
            )
            ee.Initialize(credentials)
            
            self.authenticated = True
            logger.info("GEE service account authentication successful")
            return True
            
        except Exception as e:
            logger.error(f"GEE service account authentication failed: {e}")
            return False
    
    def authenticate_user(self) -> bool:
        """Authenticate using user credentials.
        
        Returns:
            True if authentication successful, False otherwise
        """
        try:
            ee.Initialize()
            self.authenticated = True
            logger.info("GEE user authentication successful")
            return True
            
        except Exception as e:
            logger.error(f"GEE user authentication failed: {e}")
            return False
    
    def authenticate(self) -> bool:
        """Authenticate using available method.
        
        Returns:
            True if authentication successful, False otherwise
        """
        if config.GEE_SERVICE_ACCOUNT and config.GEE_PRIVATE_KEY_PATH:
            return self.authenticate_service_account()
        else:
            return self.authenticate_user()


class GEEDataCollector:
    """Google Earth Engine data collector."""
    
    def __init__(self):
        """Initialize GEE data collector."""
        self.auth = GEEAuthenticator()
        if not self.auth.authenticate():
            raise RuntimeError("GEE authentication failed")
    
    def get_modis_lst(
        self,
        start_date: str,
        end_date: str,
        aoi: Optional[ee.Geometry] = None,
        resolution: int = 1000,
    ) -> ee.Image:
        """Get MODIS Land Surface Temperature data.
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            aoi: Area of interest geometry
            resolution: Target resolution in meters
            
        Returns:
            MODIS LST image
        """
        # MODIS LST collection
        modis_lst = ee.ImageCollection("MODIS/061/MOD11A2")
        
        # Filter by date
        filtered = modis_lst.filterDate(start_date, end_date)
        
        # Select LST band and convert to Celsius
        lst_k = filtered.select("LST_Day_1km")
        lst_celsius = lst_k.multiply(0.02).subtract(273.15)  # Convert to Celsius
        
        # Mosaic and clip
        mosaic = lst_celsius.mosaic()
        
        if aoi:
            mosaic = mosaic.clip(aoi)
        
        # Resample to target resolution
        if resolution != 1000:
            scale_factor = resolution / 1000
            mosaic = mosaic.resample("bilinear").reproject(
                scale=resolution,
                crs="EPSG:4326"
            )
        
        return mosaic
    
    def get_landsat_lst(
        self,
        start_date: str,
        end_date: str,
        aoi: Optional[ee.Geometry] = None,
        resolution: int = 30,
    ) -> ee.Image:
        """Get Landsat Land Surface Temperature data.
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            aoi: Area of interest geometry
            resolution: Target resolution in meters
            
        Returns:
            Landsat LST image
        """
        # Landsat 8/9 collection
        landsat = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        
        # Filter by date and cloud cover
        filtered = landsat.filterDate(start_date, end_date).filter(
            ee.Filter.lt("CLOUD_COVER", 20)
        )
        
        if aoi:
            filtered = filtered.filterBounds(aoi)
        
        # Calculate LST using split-window algorithm
        def calculate_lst(image):
            # Get thermal bands
            t10 = image.select("ST_B10")
            t11 = image.select("ST_B11")
            
            # Simple split-window algorithm
            lst = t10.multiply(1.3787).add(t11.multiply(-0.3787)).add(0.183)
            
            return lst.multiply(0.00341802).add(149.0).subtract(273.15)  # Convert to Celsius
        
        # Apply LST calculation and mosaic
        lst_collection = filtered.map(calculate_lst)
        mosaic = lst_collection.mosaic()
        
        if aoi:
            mosaic = mosaic.clip(aoi)
        
        return mosaic
    
    def get_ndvi(
        self,
        start_date: str,
        end_date: str,
        aoi: Optional[ee.Geometry] = None,
        source: str = "landsat",
        resolution: int = 30,
    ) -> ee.Image:
        """Get NDVI data.
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            aoi: Area of interest geometry
            source: Data source ('landsat' or 'sentinel')
            resolution: Target resolution in meters
            
        Returns:
            NDVI image
        """
        if source == "landsat":
            # Landsat 8/9 collection
            collection = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
            nir_band = "SR_B5"
            red_band = "SR_B4"
        elif source == "sentinel":
            # Sentinel-2 collection
            collection = ee.ImageCollection("COPERNICUS/S2_SR")
            nir_band = "B8"
            red_band = "B4"
        else:
            raise ValueError(f"Unsupported NDVI source: {source}")
        
        # Filter by date and cloud cover
        filtered = collection.filterDate(start_date, end_date)
        
        if source == "landsat":
            filtered = filtered.filter(ee.Filter.lt("CLOUD_COVER", 20))
        elif source == "sentinel":
            filtered = filtered.filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
        
        if aoi:
            filtered = filtered.filterBounds(aoi)
        
        # Calculate NDVI
        def calculate_ndvi(image):
            nir = image.select(nir_band)
            red = image.select(red_band)
            ndvi = nir.subtract(red).divide(nir.add(red))
            return ndvi
        
        # Apply NDVI calculation and mosaic
        ndvi_collection = filtered.map(calculate_ndvi)
        mosaic = ndvi_collection.mosaic()
        
        if aoi:
            mosaic = mosaic.clip(aoi)
        
        # Resample to target resolution
        if resolution != 30:
            mosaic = mosaic.resample("bilinear").reproject(
                scale=resolution,
                crs="EPSG:4326"
            )
        
        return mosaic
    
    def get_albedo(
        self,
        start_date: str,
        end_date: str,
        aoi: Optional[ee.Geometry] = None,
        resolution: int = 500,
    ) -> ee.Image:
        """Get surface albedo data from MODIS.
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            aoi: Area of interest geometry
            resolution: Target resolution in meters
            
        Returns:
            Albedo image
        """
        # MODIS albedo collection
        albedo_collection = ee.ImageCollection("MODIS/061/MCD43A3")
        
        # Filter by date
        filtered = albedo_collection.filterDate(start_date, end_date)
        
        if aoi:
            filtered = filtered.filterBounds(aoi)
        
        # Select white-sky albedo
        albedo = filtered.select("Albedo_WSA_shortwave")
        
        # Mosaic and clip
        mosaic = albedo.mosaic()
        
        if aoi:
            mosaic = mosaic.clip(aoi)
        
        # Resample to target resolution
        if resolution != 500:
            mosaic = mosaic.resample("bilinear").reproject(
                scale=resolution,
                crs="EPSG:4326"
            )
        
        return mosaic
    
    def get_elevation(self, aoi: Optional[ee.Geometry] = None) -> ee.Image:
        """Get elevation data from SRTM.
        
        Args:
            aoi: Area of interest geometry
            
        Returns:
            Elevation image
        """
        # SRTM elevation
        elevation = ee.Image("USGS/SRTMGL1_003")
        
        if aoi:
            elevation = elevation.clip(aoi)
        
        return elevation
    
    def get_impervious_surface(
        self,
        aoi: Optional[ee.Geometry] = None,
        resolution: int = 30,
    ) -> ee.Image:
        """Get impervious surface data.
        
        Args:
            aoi: Area of interest geometry
            resolution: Target resolution in meters
            
        Returns:
            Impervious surface image
        """
        # Global Artificial Impervious Area (GAIA)
        impervious = ee.Image("CIESIN/GPWv411/GPW_Built_Settlement_Surface")
        
        if aoi:
            impervious = impervious.clip(aoi)
        
        # Resample to target resolution
        if resolution != 30:
            impervious = impervious.resample("bilinear").reproject(
                scale=resolution,
                crs="EPSG:4326"
            )
        
        return impervious
    
    def get_land_cover(
        self,
        aoi: Optional[ee.Geometry] = None,
        resolution: int = 10,
    ) -> ee.Image:
        """Get land cover data from ESA WorldCover.
        
        Args:
            aoi: Area of interest geometry
            resolution: Target resolution in meters
            
        Returns:
            Land cover image
        """
        # ESA WorldCover
        land_cover = ee.ImageCollection("ESA/WorldCover/v100").first()
        
        if aoi:
            land_cover = land_cover.clip(aoi)
        
        # Resample to target resolution
        if resolution != 10:
            land_cover = land_cover.resample("nearest").reproject(
                scale=resolution,
                crs="EPSG:4326"
            )
        
        return land_cover
    
    def get_population(
        self,
        aoi: Optional[ee.Geometry] = None,
        resolution: int = 1000,
    ) -> ee.Image:
        """Get population density data.
        
        Args:
            aoi: Area of interest geometry
            resolution: Target resolution in meters
            
        Returns:
            Population density image
        """
        # WorldPop population density
        population = ee.ImageCollection("CIESIN/GPWv411/GPW_Population_Density")
        
        # Get most recent year
        population = population.sort("system:time_start", False).first()
        
        if aoi:
            population = population.clip(aoi)
        
        # Resample to target resolution
        if resolution != 1000:
            population = population.resample("bilinear").reproject(
                scale=resolution,
                crs="EPSG:4326"
            )
        
        return population
    
    def get_nighttime_lights(
        self,
        start_date: str,
        end_date: str,
        aoi: Optional[ee.Geometry] = None,
        resolution: int = 500,
    ) -> ee.Image:
        """Get nighttime lights data from VIIRS.
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            aoi: Area of interest geometry
            resolution: Target resolution in meters
            
        Returns:
            Nighttime lights image
        """
        # VIIRS nighttime lights
        viirs = ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG")
        
        # Filter by date
        filtered = viirs.filterDate(start_date, end_date)
        
        if aoi:
            filtered = filtered.filterBounds(aoi)
        
        # Select radiance band
        lights = filtered.select("avg_rad")
        
        # Mosaic and clip
        mosaic = lights.mosaic()
        
        if aoi:
            mosaic = mosaic.clip(aoi)
        
        # Resample to target resolution
        if resolution != 500:
            mosaic = mosaic.resample("bilinear").reproject(
                scale=resolution,
                crs="EPSG:4326"
            )
        
        return mosaic
    
    def export_to_geotiff(
        self,
        image: ee.Image,
        output_path: Union[str, Path],
        aoi: Optional[ee.Geometry] = None,
        scale: int = 1000,
        crs: str = "EPSG:4326",
    ) -> None:
        """Export GEE image to GeoTIFF.
        
        Args:
            image: GEE image to export
            output_path: Output file path
            aoi: Area of interest geometry
            scale: Export scale in meters
            crs: Coordinate reference system
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if aoi:
            image = image.clip(aoi)
        
        # Export to GeoTIFF
        geemap.ee_to_geotiff(
            image,
            str(output_path),
            scale=scale,
            crs=crs,
            region=aoi,
        )
        
        logger.info(f"Exported GEE image to {output_path}")
    
    def get_global_lst_composite(
        self,
        start_date: str,
        end_date: str,
        resolution: int = 1000,
    ) -> ee.Image:
        """Get global LST composite for UHI analysis.
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            resolution: Target resolution in meters
            
        Returns:
            Global LST composite image
        """
        # Get MODIS LST
        lst = self.get_modis_lst(start_date, end_date, resolution=resolution)
        
        # Apply quality filters
        # Remove extreme values
        lst = lst.clamp(-50, 80)  # Reasonable temperature range in Celsius
        
        return lst
    
    def get_aoi_data(
        self,
        aoi: ee.Geometry,
        start_date: str,
        end_date: str,
        resolution: int = 30,
    ) -> Dict[str, ee.Image]:
        """Get all required data for AOI analysis.
        
        Args:
            aoi: Area of interest geometry
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            resolution: Target resolution in meters
            
        Returns:
            Dictionary of data layers
        """
        data = {}
        
        # Get LST (use Landsat for AOI)
        data["lst"] = self.get_landsat_lst(start_date, end_date, aoi, resolution)
        
        # Get NDVI
        data["ndvi"] = self.get_ndvi(start_date, end_date, aoi, "landsat", resolution)
        
        # Get albedo
        data["albedo"] = self.get_albedo(start_date, end_date, aoi, resolution)
        
        # Get elevation
        data["elevation"] = self.get_elevation(aoi)
        
        # Get impervious surface
        data["impervious"] = self.get_impervious_surface(aoi, resolution)
        
        # Get land cover
        data["land_cover"] = self.get_land_cover(aoi, resolution)
        
        # Get population
        data["population"] = self.get_population(aoi, resolution)
        
        # Get nighttime lights
        data["nighttime_lights"] = self.get_nighttime_lights(start_date, end_date, aoi, resolution)
        
        return data


def create_delhi_aoi() -> ee.Geometry:
    """Create Delhi area of interest for testing.
    
    Returns:
        Delhi AOI geometry
    """
    # Delhi bounding box (approximate)
    delhi_bbox = ee.Geometry.Rectangle([
        76.8, 28.4, 77.4, 28.9  # minLon, minLat, maxLon, maxLat
    ])
    
    return delhi_bbox


def create_global_aoi() -> ee.Geometry:
    """Create global area of interest.
    
    Returns:
        Global AOI geometry
    """
    # Global bounding box
    global_bbox = ee.Geometry.Rectangle([
        -180, -90, 180, 90  # minLon, minLat, maxLon, maxLat
    ])
    
    return global_bbox
