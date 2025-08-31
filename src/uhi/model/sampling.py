"""Sampling module for UHI machine learning."""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import xarray as xr

from ..config import config
from ..utils.io import load_geotiff, save_csv
from ..utils.logging import get_logger

logger = get_logger(__name__)


class UHISampler:
    """UHI data sampler for machine learning."""
    
    def __init__(self):
        """Initialize UHI sampler."""
        self.random_state = config.RANDOM_STATE
        self.test_size = config.TEST_SIZE
    
    def create_stratified_samples(
        self,
        uhi: xr.DataArray,
        features: Dict[str, xr.DataArray],
        urban_mask: xr.DataArray,
        rural_mask: xr.DataArray,
        n_samples_per_class: int = 1000,
        random_state: Optional[int] = None,
    ) -> pd.DataFrame:
        """Create stratified samples for training.
        
        Args:
            uhi: UHI intensity data
            features: Dictionary of feature DataArrays
            urban_mask: Binary urban mask
            rural_mask: Binary rural mask
            n_samples_per_class: Number of samples per class
            random_state: Random state for reproducibility
            
        Returns:
            DataFrame with samples
        """
        random_state = random_state or self.random_state
        np.random.seed(random_state)
        
        samples = []
        
        # Sample from urban areas
        urban_samples = self._sample_from_mask(
            uhi, features, urban_mask, n_samples_per_class, "urban"
        )
        samples.extend(urban_samples)
        
        # Sample from rural areas
        rural_samples = self._sample_from_mask(
            uhi, features, rural_mask, n_samples_per_class, "rural"
        )
        samples.extend(rural_samples)
        
        # Create DataFrame
        df = pd.DataFrame(samples)
        
        logger.info(f"Created {len(df)} stratified samples")
        return df
    
    def _sample_from_mask(
        self,
        uhi: xr.DataArray,
        features: Dict[str, xr.DataArray],
        mask: xr.DataArray,
        n_samples: int,
        class_label: str,
    ) -> List[Dict]:
        """Sample from masked area.
        
        Args:
            uhi: UHI intensity data
            features: Dictionary of feature DataArrays
            mask: Binary mask
            n_samples: Number of samples
            class_label: Class label
            
        Returns:
            List of sample dictionaries
        """
        # Get valid pixel indices
        valid_indices = np.where(mask.values == 1)
        
        if len(valid_indices[0]) == 0:
            logger.warning(f"No valid pixels found for class: {class_label}")
            return []
        
        # Sample indices
        n_valid = len(valid_indices[0])
        n_samples = min(n_samples, n_valid)
        
        sample_indices = np.random.choice(
            n_valid, size=n_samples, replace=False
        )
        
        y_indices = valid_indices[0][sample_indices]
        x_indices = valid_indices[1][sample_indices]
        
        samples = []
        
        for i in range(n_samples):
            y_idx, x_idx = y_indices[i], x_indices[i]
            
            # Extract features
            sample = {
                "x": x_idx,
                "y": y_idx,
                "class": class_label,
                "uhi": float(uhi.values[y_idx, x_idx]),
            }
            
            # Add feature values
            for feature_name, feature_data in features.items():
                sample[feature_name] = float(feature_data.values[y_idx, x_idx])
            
            samples.append(sample)
        
        return samples
    
    def create_random_samples(
        self,
        uhi: xr.DataArray,
        features: Dict[str, xr.DataArray],
        n_samples: int = 5000,
        random_state: Optional[int] = None,
    ) -> pd.DataFrame:
        """Create random samples from data.
        
        Args:
            uhi: UHI intensity data
            features: Dictionary of feature DataArrays
            n_samples: Number of samples
            random_state: Random state for reproducibility
            
        Returns:
            DataFrame with samples
        """
        random_state = random_state or self.random_state
        np.random.seed(random_state)
        
        # Get valid pixel indices (exclude nodata)
        nodata = uhi.attrs.get("nodata", -9999.0)
        valid_indices = np.where(uhi.values != nodata)
        
        if len(valid_indices[0]) == 0:
            logger.warning("No valid pixels found")
            return pd.DataFrame()
        
        # Sample indices
        n_valid = len(valid_indices[0])
        n_samples = min(n_samples, n_valid)
        
        sample_indices = np.random.choice(
            n_valid, size=n_samples, replace=False
        )
        
        y_indices = valid_indices[0][sample_indices]
        x_indices = valid_indices[1][sample_indices]
        
        samples = []
        
        for i in range(n_samples):
            y_idx, x_idx = y_indices[i], x_indices[i]
            
            # Extract features
            sample = {
                "x": x_idx,
                "y": y_idx,
                "uhi": float(uhi.values[y_idx, x_idx]),
            }
            
            # Add feature values
            for feature_name, feature_data in features.items():
                sample[feature_name] = float(feature_data.values[y_idx, x_idx])
            
            samples.append(sample)
        
        df = pd.DataFrame(samples)
        logger.info(f"Created {len(df)} random samples")
        return df
    
    def split_train_test(
        self,
        samples: pd.DataFrame,
        test_size: Optional[float] = None,
        random_state: Optional[int] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split samples into train and test sets.
        
        Args:
            samples: Sample DataFrame
            test_size: Test set fraction
            random_state: Random state for reproducibility
            
        Returns:
            Tuple of (train_df, test_df)
        """
        test_size = test_size or self.test_size
        random_state = random_state or self.random_state
        
        # Shuffle and split
        shuffled = samples.sample(frac=1, random_state=random_state)
        split_idx = int(len(shuffled) * (1 - test_size))
        
        train_df = shuffled.iloc[:split_idx]
        test_df = shuffled.iloc[split_idx:]
        
        logger.info(f"Split {len(samples)} samples into {len(train_df)} train and {len(test_df)} test")
        
        return train_df, test_df
    
    def prepare_features(
        self,
        samples: pd.DataFrame,
        feature_names: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare features and targets for training.
        
        Args:
            samples: Sample DataFrame
            feature_names: List of feature names to use
            
        Returns:
            Tuple of (X, y) arrays
        """
        if feature_names is None:
            # Default feature names
            feature_names = [
                "ndvi", "albedo", "impervious", "population", 
                "nighttime_lights", "elevation"
            ]
        
        # Filter available features
        available_features = [f for f in feature_names if f in samples.columns]
        
        if not available_features:
            raise ValueError("No valid features found in samples")
        
        # Prepare feature matrix
        X = samples[available_features].values
        
        # Prepare target vector
        y = samples["uhi"].values
        
        logger.info(f"Prepared {X.shape[0]} samples with {X.shape[1]} features")
        
        return X, y
    
    def save_samples(
        self,
        samples: pd.DataFrame,
        output_path: Union[str, Path],
    ) -> None:
        """Save samples to CSV file.
        
        Args:
            samples: Sample DataFrame
            output_path: Output file path
        """
        save_csv(samples, output_path)
        logger.info(f"Saved {len(samples)} samples to {output_path}")


def create_uhi_samples(
    uhi_path: Union[str, Path],
    feature_paths: Dict[str, Union[str, Path]],
    urban_mask_path: Union[str, Path],
    rural_mask_path: Union[str, Path],
    output_path: Union[str, Path],
    n_samples_per_class: int = 1000,
) -> pd.DataFrame:
    """Create UHI samples for training.
    
    Args:
        uhi_path: UHI GeoTIFF file path
        feature_paths: Dictionary of feature file paths
        urban_mask_path: Urban mask file path
        rural_mask_path: Rural mask file path
        output_path: Output CSV file path
        n_samples_per_class: Number of samples per class
        
    Returns:
        Sample DataFrame
    """
    # Load data
    uhi = load_geotiff(uhi_path)
    urban_mask = load_geotiff(urban_mask_path)
    rural_mask = load_geotiff(rural_mask_path)
    
    # Load features
    features = {}
    for feature_name, feature_path in feature_paths.items():
        features[feature_name] = load_geotiff(feature_path)
    
    # Create sampler
    sampler = UHISampler()
    
    # Create samples
    samples = sampler.create_stratified_samples(
        uhi, features, urban_mask, rural_mask, n_samples_per_class
    )
    
    # Save samples
    sampler.save_samples(samples, output_path)
    
    return samples
