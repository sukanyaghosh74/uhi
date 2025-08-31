"""Pytest configuration and fixtures for UHI project."""

import tempfile
from pathlib import Path
from typing import Generator

import pytest
import xarray as xr
import numpy as np

from uhi.config import config


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for testing."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


@pytest.fixture
def sample_dataarray() -> xr.DataArray:
    """Create a sample DataArray for testing."""
    # Create a small test grid
    x_coords = np.linspace(0, 1, 10)
    y_coords = np.linspace(0, 1, 10)
    
    # Create random data
    data = np.random.rand(10, 10) * 50 + 20  # Temperature-like values
    
    return xr.DataArray(
        data,
        coords={"x": x_coords, "y": y_coords},
        dims=["y", "x"],
        attrs={"units": "celsius", "long_name": "temperature"}
    )


@pytest.fixture
def sample_uhi_dataarray() -> xr.DataArray:
    """Create a sample UHI DataArray for testing."""
    # Create a small test grid
    x_coords = np.linspace(0, 1, 10)
    y_coords = np.linspace(0, 1, 10)
    
    # Create UHI-like data (-5 to 15°C range)
    data = np.random.rand(10, 10) * 20 - 5
    
    return xr.DataArray(
        data,
        coords={"x": x_coords, "y": y_coords},
        dims=["y", "x"],
        attrs={"units": "celsius", "long_name": "UHI intensity"}
    )


@pytest.fixture
def sample_ndvi_dataarray() -> xr.DataArray:
    """Create a sample NDVI DataArray for testing."""
    # Create a small test grid
    x_coords = np.linspace(0, 1, 10)
    y_coords = np.linspace(0, 1, 10)
    
    # Create NDVI-like data (-1 to 1 range)
    data = np.random.rand(10, 10) * 2 - 1
    
    return xr.DataArray(
        data,
        coords={"x": x_coords, "y": y_coords},
        dims=["y", "x"],
        attrs={"units": "dimensionless", "long_name": "NDVI"}
    )


@pytest.fixture
def delhi_bounds() -> tuple:
    """Delhi bounding box for testing."""
    return (76.8, 28.4, 77.4, 28.9)  # minLon, minLat, maxLon, maxLat


@pytest.fixture
def test_config():
    """Test configuration."""
    # Override config for testing
    config.ARTIFACT_DIR = Path("tests/artifacts")
    config.CACHE_DIR = Path("tests/cache")
    config.TARGET_RES_M = 100
    config.R_KM = 5
    return config


@pytest.fixture(autouse=True)
def setup_test_environment(test_config):
    """Setup test environment."""
    # Create test directories
    test_config.ARTIFACT_DIR.mkdir(exist_ok=True)
    test_config.CACHE_DIR.mkdir(exist_ok=True)
    
    yield
    
    # Cleanup (optional - let pytest handle cleanup)
    pass
