"""Prediction module for UHI machine learning."""

import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Union

import xarray as xr

from ..utils.io import load_geotiff, save_geotiff
from ..utils.logging import get_logger

logger = get_logger(__name__)


class UHIPredictor:
    """UHI model predictor."""
    
    def __init__(self):
        """Initialize UHI predictor."""
        pass
    
    def predict_uhi(
        self,
        model,
        features: Dict[str, xr.DataArray],
        feature_names: Optional[List[str]] = None,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Predict UHI using trained model.
        
        Args:
            model: Trained model
            features: Dictionary of feature DataArrays
            feature_names: List of feature names to use
            output_path: Optional output path
            
        Returns:
            Predicted UHI DataArray
        """
        if feature_names is None:
            # Default feature names
            feature_names = [
                "ndvi", "albedo", "impervious", "population", 
                "nighttime_lights", "elevation"
            ]
        
        # Get reference raster for output
        reference_raster = list(features.values())[0]
        
        # Prepare feature stack
        feature_stack = self._prepare_feature_stack(features, feature_names)
        
        # Reshape for prediction
        original_shape = feature_stack.shape
        feature_stack_flat = feature_stack.reshape(-1, feature_stack.shape[-1])
        
        # Remove rows with NaN values
        valid_mask = ~np.isnan(feature_stack_flat).any(axis=1)
        valid_features = feature_stack_flat[valid_mask]
        
        # Predict
        predictions = np.full(feature_stack_flat.shape[0], np.nan)
        predictions[valid_mask] = model.predict(valid_features)
        
        # Reshape back
        predictions = predictions.reshape(original_shape[:-1])
        
        # Create DataArray
        predicted_uhi = xr.DataArray(
            predictions,
            coords=reference_raster.coords,
            dims=reference_raster.dims,
            attrs={
                "long_name": "Predicted Urban Heat Island",
                "units": "Celsius",
                "description": "UHI predicted by machine learning model",
                "nodata": np.nan,
            }
        )
        
        # Save if output path provided
        if output_path:
            save_geotiff(predicted_uhi, output_path)
            logger.info(f"Saved predicted UHI to {output_path}")
        
        return predicted_uhi
    
    def _prepare_feature_stack(
        self,
        features: Dict[str, xr.DataArray],
        feature_names: List[str],
    ) -> np.ndarray:
        """Prepare feature stack for prediction.
        
        Args:
            features: Dictionary of feature DataArrays
            feature_names: List of feature names to use
            
        Returns:
            Feature stack array
        """
        # Get reference raster
        reference_raster = list(features.values())[0]
        
        # Initialize feature stack
        feature_stack = np.full(
            (*reference_raster.shape, len(feature_names)),
            np.nan,
            dtype=np.float32
        )
        
        # Fill feature stack
        for i, feature_name in enumerate(feature_names):
            if feature_name in features:
                feature_data = features[feature_name]
                
                # Ensure same shape
                if feature_data.shape != reference_raster.shape:
                    # Resample to match reference
                    feature_data = feature_data.interp(
                        x=reference_raster.x,
                        y=reference_raster.y,
                        method="linear"
                    )
                
                feature_stack[..., i] = feature_data.values
            else:
                logger.warning(f"Feature '{feature_name}' not found in features")
        
        return feature_stack
    
    def blend_predictions(
        self,
        observed_uhi: xr.DataArray,
        predicted_uhi: xr.DataArray,
        blend_weight: float = 0.5,
        output_path: Optional[Union[str, Path]] = None,
    ) -> xr.DataArray:
        """Blend observed and predicted UHI.
        
        Args:
            observed_uhi: Observed UHI data
            predicted_uhi: Predicted UHI data
            blend_weight: Weight for predicted UHI (0-1)
            output_path: Optional output path
            
        Returns:
            Blended UHI DataArray
        """
        # Get nodata values
        observed_nodata = observed_uhi.attrs.get("nodata", -9999.0)
        predicted_nodata = predicted_uhi.attrs.get("nodata", np.nan)
        
        # Create masks
        observed_valid = observed_uhi != observed_nodata
        predicted_valid = ~np.isnan(predicted_uhi)
        
        # Blend where both are valid
        blended = xr.full_like(observed_uhi, np.nan)
        
        # Where only observed is valid
        blended = blended.where(~observed_valid, observed_uhi)
        
        # Where only predicted is valid
        blended = blended.where(~predicted_valid, predicted_uhi)
        
        # Where both are valid, blend
        both_valid = observed_valid & predicted_valid
        blended = blended.where(
            ~both_valid,
            (1 - blend_weight) * observed_uhi + blend_weight * predicted_uhi
        )
        
        # Add metadata
        blended.attrs.update({
            "long_name": "Blended Urban Heat Island",
            "units": "Celsius",
            "description": f"Blended UHI: {1-blend_weight:.1f}*observed + {blend_weight:.1f}*predicted",
            "blend_weight": blend_weight,
            "nodata": np.nan,
        })
        
        # Save if output path provided
        if output_path:
            save_geotiff(blended, output_path)
            logger.info(f"Saved blended UHI to {output_path}")
        
        return blended
    
    def predict_uhi_pipeline(
        self,
        model_path: Union[str, Path],
        feature_paths: Dict[str, Union[str, Path]],
        output_path: Union[str, Path],
        feature_names: Optional[List[str]] = None,
        observed_uhi_path: Optional[Union[str, Path]] = None,
        blend_weight: float = 0.5,
    ) -> Dict:
        """Predict UHI end-to-end.
        
        Args:
            model_path: Path to trained model
            feature_paths: Dictionary of feature file paths
            output_path: Output predicted UHI file path
            feature_names: List of feature names to use
            observed_uhi_path: Optional observed UHI file path for blending
            blend_weight: Weight for predicted UHI in blending
            
        Returns:
            Dictionary with prediction results
        """
        # Load model
        from .train import UHITrainer
        trainer = UHITrainer()
        model = trainer.load_model(model_path)
        
        # Load features
        features = {}
        for feature_name, feature_path in feature_paths.items():
            features[feature_name] = load_geotiff(feature_path)
        
        # Predict UHI
        predicted_uhi = self.predict_uhi(model, features, feature_names, output_path)
        
        results = {
            "predicted_uhi": predicted_uhi,
            "model_path": str(model_path),
        }
        
        # Blend with observed if provided
        if observed_uhi_path:
            observed_uhi = load_geotiff(observed_uhi_path)
            blended_path = Path(output_path).parent / "blended_uhi.tif"
            
            blended_uhi = self.blend_predictions(
                observed_uhi, predicted_uhi, blend_weight, blended_path
            )
            
            results["blended_uhi"] = blended_uhi
            results["blended_path"] = str(blended_path)
        
        logger.info(f"Completed UHI prediction")
        return results


def predict_uhi(
    model_path: Union[str, Path],
    feature_paths: Dict[str, Union[str, Path]],
    output_path: Union[str, Path],
    feature_names: Optional[List[str]] = None,
    observed_uhi_path: Optional[Union[str, Path]] = None,
    blend_weight: float = 0.5,
) -> Dict:
    """Predict UHI using trained model.
    
    Args:
        model_path: Path to trained model
        feature_paths: Dictionary of feature file paths
        output_path: Output predicted UHI file path
        feature_names: List of feature names to use
        observed_uhi_path: Optional observed UHI file path for blending
        blend_weight: Weight for predicted UHI in blending
        
    Returns:
        Dictionary with prediction results
    """
    predictor = UHIPredictor()
    return predictor.predict_uhi_pipeline(
        model_path, feature_paths, output_path, feature_names, observed_uhi_path, blend_weight
    )
