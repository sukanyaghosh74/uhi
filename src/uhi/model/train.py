"""Training module for UHI machine learning."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, r2_score

from ..config import config
from ..utils.io import save_csv, save_json
from ..utils.logging import get_logger

logger = get_logger(__name__)


class UHITrainer:
    """UHI model trainer."""
    
    def __init__(self):
        """Initialize UHI trainer."""
        self.random_state = config.RANDOM_STATE
        self.n_estimators = config.N_ESTIMATORS
        self.max_depth = config.MAX_DEPTH
    
    def train_random_forest(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: Optional[np.ndarray] = None,
        y_test: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
        **kwargs,
    ) -> Tuple[RandomForestRegressor, Dict]:
        """Train Random Forest model.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_test: Test features (optional)
            y_test: Test targets (optional)
            feature_names: Feature names
            **kwargs: Additional model parameters
            
        Returns:
            Tuple of (trained_model, training_info)
        """
        # Set default parameters
        model_params = {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "random_state": self.random_state,
            "n_jobs": -1,  # Use all cores
        }
        model_params.update(kwargs)
        
        # Create and train model
        model = RandomForestRegressor(**model_params)
        model.fit(X_train, y_train)
        
        # Prepare training info
        training_info = {
            "model_type": "RandomForestRegressor",
            "parameters": model_params,
            "n_samples": len(X_train),
            "n_features": X_train.shape[1],
            "feature_names": feature_names,
        }
        
        # Evaluate on test set if provided
        if X_test is not None and y_test is not None:
            y_pred = model.predict(X_test)
            training_info.update({
                "test_mse": float(mean_squared_error(y_test, y_pred)),
                "test_r2": float(r2_score(y_test, y_pred)),
                "test_rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            })
        
        # Evaluate on training set
        y_train_pred = model.predict(X_train)
        training_info.update({
            "train_mse": float(mean_squared_error(y_train, y_train_pred)),
            "train_r2": float(r2_score(y_train, y_train_pred)),
            "train_rmse": float(np.sqrt(mean_squared_error(y_train, y_train_pred))),
        })
        
        logger.info(f"Trained Random Forest with {len(X_train)} samples and {X_train.shape[1]} features")
        logger.info(f"Training R²: {training_info['train_r2']:.3f}")
        if X_test is not None:
            logger.info(f"Test R²: {training_info['test_r2']:.3f}")
        
        return model, training_info
    
    def compute_feature_importance(
        self,
        model: RandomForestRegressor,
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_names: Optional[List[str]] = None,
        n_repeats: int = 10,
    ) -> Dict:
        """Compute feature importance using permutation importance.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test targets
            feature_names: Feature names
            n_repeats: Number of repeats for permutation importance
            
        Returns:
            Dictionary with feature importance information
        """
        # Compute permutation importance
        perm_importance = permutation_importance(
            model, X_test, y_test, n_repeats=n_repeats, random_state=self.random_state
        )
        
        # Get feature names
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(X_test.shape[1])]
        
        # Create importance DataFrame
        importance_df = pd.DataFrame({
            "factor": feature_names,
            "score": perm_importance.importances_mean,
            "std": perm_importance.importances_std,
        })
        
        # Sort by importance
        importance_df = importance_df.sort_values("score", key=abs, ascending=False)
        
        # Create output format
        factor_importance = []
        for _, row in importance_df.iterrows():
            factor_importance.append({
                "factor": row["factor"],
                "score": float(row["score"]),
            })
        
        importance_info = {
            "factor_importance": factor_importance,
            "n_repeats": n_repeats,
            "feature_names": feature_names,
        }
        
        logger.info(f"Computed feature importance for {len(feature_names)} features")
        
        return importance_info
    
    def save_model(
        self,
        model: RandomForestRegressor,
        output_path: Union[str, Path],
    ) -> None:
        """Save trained model.
        
        Args:
            model: Trained model
            output_path: Output file path
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(exist_ok=True)
        
        joblib.dump(model, output_path)
        logger.info(f"Saved model to {output_path}")
    
    def load_model(
        self,
        model_path: Union[str, Path],
    ) -> RandomForestRegressor:
        """Load trained model.
        
        Args:
            model_path: Model file path
            
        Returns:
            Loaded model
        """
        model = joblib.load(model_path)
        logger.info(f"Loaded model from {model_path}")
        return model
    
    def train_uhi_model(
        self,
        samples_path: Union[str, Path],
        model_output_path: Union[str, Path],
        importance_output_path: Union[str, Path],
        feature_names: Optional[List[str]] = None,
        test_size: Optional[float] = None,
    ) -> Dict:
        """Train UHI model end-to-end.
        
        Args:
            samples_path: Path to samples CSV file
            model_output_path: Path to save trained model
            importance_output_path: Path to save feature importance
            feature_names: List of feature names to use
            test_size: Test set fraction
            
        Returns:
            Dictionary with training results
        """
        # Load samples
        samples = pd.read_csv(samples_path)
        
        # Prepare features
        from .sampling import UHISampler
        sampler = UHISampler()
        X, y = sampler.prepare_features(samples, feature_names)
        
        # Split train/test
        train_df, test_df = sampler.split_train_test(samples, test_size)
        X_train, y_train = sampler.prepare_features(train_df, feature_names)
        X_test, y_test = sampler.prepare_features(test_df, feature_names)
        
        # Train model
        model, training_info = self.train_random_forest(
            X_train, y_train, X_test, y_test, feature_names
        )
        
        # Compute feature importance
        importance_info = self.compute_feature_importance(
            model, X_test, y_test, feature_names
        )
        
        # Save model
        self.save_model(model, model_output_path)
        
        # Save feature importance
        importance_output_path = Path(importance_output_path)
        importance_output_path.parent.mkdir(exist_ok=True)
        
        # Save JSON
        json_path = importance_output_path.with_suffix(".json")
        save_json(importance_info, json_path)
        
        # Save CSV
        csv_path = importance_output_path.with_suffix(".csv")
        importance_df = pd.DataFrame(importance_info["factor_importance"])
        save_csv(importance_df, csv_path)
        
        # Combine results
        results = {
            "training_info": training_info,
            "importance_info": importance_info,
            "model_path": str(model_output_path),
            "importance_path": str(json_path),
        }
        
        logger.info(f"Completed UHI model training")
        return results


def train_uhi_model(
    samples_path: Union[str, Path],
    model_output_path: Union[str, Path],
    importance_output_path: Union[str, Path],
    feature_names: Optional[List[str]] = None,
    test_size: Optional[float] = None,
) -> Dict:
    """Train UHI model.
    
    Args:
        samples_path: Path to samples CSV file
        model_output_path: Path to save trained model
        importance_output_path: Path to save feature importance
        feature_names: List of feature names to use
        test_size: Test set fraction
        
    Returns:
        Dictionary with training results
    """
    trainer = UHITrainer()
    return trainer.train_uhi_model(
        samples_path, model_output_path, importance_output_path, feature_names, test_size
    )
