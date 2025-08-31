"""Export pipeline for UHI project."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd
import xarray as xr

from ..config import config
from ..utils.io import create_cog, get_raster_info, load_geotiff, save_csv, save_json
from ..utils.logging import get_logger

logger = get_logger(__name__)


class ExportProcessor:
    """Export processor for UHI outputs."""
    
    def __init__(self):
        """Initialize export processor."""
        self.artifact_dir = config.ARTIFACT_DIR
    
    def create_cog_from_geotiff(
        self,
        input_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        overview_levels: List[int] = None,
    ) -> Path:
        """Create Cloud Optimized GeoTIFF from input GeoTIFF.
        
        Args:
            input_path: Input GeoTIFF file path
            output_path: Output COG file path (optional)
            overview_levels: Overview levels to create
            
        Returns:
            Output COG file path
        """
        if overview_levels is None:
            overview_levels = [2, 4, 8, 16]
        
        if output_path is None:
            input_path = Path(input_path)
            output_path = input_path.parent / f"{input_path.stem}_cog.tif"
        
        # Create COG
        create_cog(input_path, output_path, overview_levels)
        
        logger.info(f"Created COG: {output_path}")
        return output_path
    
    def export_uhi_map(
        self,
        uhi_path: Union[str, Path],
        output_name: str = "global_uhi_map",
        create_cog: bool = True,
    ) -> Dict[str, Path]:
        """Export UHI map with metadata.
        
        Args:
            uhi_path: UHI GeoTIFF file path
            output_name: Output file name
            create_cog: Whether to create COG version
            
        Returns:
            Dictionary of exported file paths
        """
        uhi_path = Path(uhi_path)
        output_dir = self.artifact_dir / "uhi"
        output_dir.mkdir(exist_ok=True)
        
        # Copy to artifacts directory
        output_path = output_dir / f"{output_name}.tif"
        if uhi_path != output_path:
            import shutil
            shutil.copy2(uhi_path, output_path)
        
        exported_files = {"geotiff": output_path}
        
        # Create COG if requested
        if create_cog:
            cog_path = output_dir / f"{output_name}_cog.tif"
            self.create_cog_from_geotiff(output_path, cog_path)
            exported_files["cog"] = cog_path
        
        # Get raster info
        raster_info = get_raster_info(output_path)
        
        # Add metadata
        metadata = {
            "file_url": f"http://localhost:8000/static/uhi/{output_name}.tif",
            "resolution": f"{raster_info['res'][0]}m",
            "units": "Celsius",
            "projection": raster_info["crs"],
            "date_generated": datetime.now().isoformat(),
            "raster_info": raster_info,
        }
        
        # Save metadata
        metadata_path = output_dir / f"{output_name}_metadata.json"
        save_json(metadata, metadata_path)
        exported_files["metadata"] = metadata_path
        
        logger.info(f"Exported UHI map: {output_path}")
        return exported_files
    
    def export_highway_uhi_map(
        self,
        highway_uhi_path: Union[str, Path],
        output_name: str = "highway_uhi_map",
        create_cog: bool = True,
    ) -> Dict[str, Path]:
        """Export highway UHI map with metadata.
        
        Args:
            highway_uhi_path: Highway UHI GeoTIFF file path
            output_name: Output file name
            create_cog: Whether to create COG version
            
        Returns:
            Dictionary of exported file paths
        """
        highway_uhi_path = Path(highway_uhi_path)
        output_dir = self.artifact_dir / "highway"
        output_dir.mkdir(exist_ok=True)
        
        # Copy to artifacts directory
        output_path = output_dir / f"{output_name}.tif"
        if highway_uhi_path != output_path:
            import shutil
            shutil.copy2(highway_uhi_path, output_path)
        
        exported_files = {"geotiff": output_path}
        
        # Create COG if requested
        if create_cog:
            cog_path = output_dir / f"{output_name}_cog.tif"
            self.create_cog_from_geotiff(output_path, cog_path)
            exported_files["cog"] = cog_path
        
        # Get raster info
        raster_info = get_raster_info(output_path)
        
        # Add metadata
        metadata = {
            "file_url": f"http://localhost:8000/static/highway/{output_name}.tif",
            "buffer_m": config.BUFFER_M,
            "units": "Celsius",
            "projection": raster_info["crs"],
            "date_generated": datetime.now().isoformat(),
            "raster_info": raster_info,
        }
        
        # Save metadata
        metadata_path = output_dir / f"{output_name}_metadata.json"
        save_json(metadata, metadata_path)
        exported_files["metadata"] = metadata_path
        
        logger.info(f"Exported highway UHI map: {output_path}")
        return exported_files
    
    def export_factor_importance(
        self,
        importance_data: Dict[str, Any],
        output_name: str = "factor_importance",
    ) -> Dict[str, Path]:
        """Export factor importance data.
        
        Args:
            importance_data: Factor importance data
            output_name: Output file name
            
        Returns:
            Dictionary of exported file paths
        """
        output_dir = self.artifact_dir / "importance"
        output_dir.mkdir(exist_ok=True)
        
        exported_files = {}
        
        # Export JSON
        json_path = output_dir / f"{output_name}.json"
        save_json(importance_data, json_path)
        exported_files["json"] = json_path
        
        # Export CSV
        if "factor_importance" in importance_data:
            df = pd.DataFrame(importance_data["factor_importance"])
            csv_path = output_dir / f"{output_name}.csv"
            save_csv(df, csv_path)
            exported_files["csv"] = csv_path
        
        logger.info(f"Exported factor importance: {json_path}")
        return exported_files
    
    def export_model(
        self,
        model_path: Union[str, Path],
        output_name: str = "uhi_rf",
    ) -> Path:
        """Export trained model.
        
        Args:
            model_path: Model file path
            output_name: Output file name
            
        Returns:
            Exported model file path
        """
        model_path = Path(model_path)
        output_dir = self.artifact_dir / "model"
        output_dir.mkdir(exist_ok=True)
        
        # Copy to artifacts directory
        output_path = output_dir / f"{output_name}.joblib"
        if model_path != output_path:
            import shutil
            shutil.copy2(model_path, output_path)
        
        logger.info(f"Exported model: {output_path}")
        return output_path
    
    def export_all_artifacts(
        self,
        uhi_path: Union[str, Path],
        highway_uhi_path: Optional[Union[str, Path]] = None,
        importance_data: Optional[Dict[str, Any]] = None,
        model_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Dict[str, Path]]:
        """Export all UHI artifacts.
        
        Args:
            uhi_path: UHI GeoTIFF file path
            highway_uhi_path: Highway UHI GeoTIFF file path
            importance_data: Factor importance data
            model_path: Model file path
            
        Returns:
            Dictionary of all exported artifacts
        """
        artifacts = {}
        
        # Export UHI map
        artifacts["uhi"] = self.export_uhi_map(uhi_path)
        
        # Export highway UHI map if provided
        if highway_uhi_path:
            artifacts["highway"] = self.export_highway_uhi_map(highway_uhi_path)
        
        # Export factor importance if provided
        if importance_data:
            artifacts["importance"] = self.export_factor_importance(importance_data)
        
        # Export model if provided
        if model_path:
            model_output_path = self.export_model(model_path)
            artifacts["model"] = {"joblib": model_output_path}
        
        logger.info(f"Exported {len(artifacts)} artifact types")
        return artifacts


def export_global_uhi_artifacts(
    uhi_path: Union[str, Path],
    highway_uhi_path: Optional[Union[str, Path]] = None,
    importance_data: Optional[Dict[str, Any]] = None,
    model_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Dict[str, Path]]:
    """Export global UHI artifacts.
    
    Args:
        uhi_path: UHI GeoTIFF file path
        highway_uhi_path: Highway UHI GeoTIFF file path
        importance_data: Factor importance data
        model_path: Model file path
        
    Returns:
        Dictionary of all exported artifacts
    """
    processor = ExportProcessor()
    return processor.export_all_artifacts(
        uhi_path, highway_uhi_path, importance_data, model_path
    )


def export_aoi_uhi_artifacts(
    uhi_path: Union[str, Path],
    highway_uhi_path: Optional[Union[str, Path]] = None,
    importance_data: Optional[Dict[str, Any]] = None,
    model_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Dict[str, Path]]:
    """Export AOI UHI artifacts.
    
    Args:
        uhi_path: UHI GeoTIFF file path
        highway_uhi_path: Highway UHI GeoTIFF file path
        importance_data: Factor importance data
        model_path: Model file path
        
    Returns:
        Dictionary of all exported artifacts
    """
    processor = ExportProcessor()
    return processor.export_all_artifacts(
        uhi_path, highway_uhi_path, importance_data, model_path
    )
