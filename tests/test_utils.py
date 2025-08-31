"""Unit tests for utility functions."""

import numpy as np
import pytest
import xarray as xr

from uhi.utils.geoutils import (
    create_bbox_polygon,
    reproject_geometry,
    buffer_geometry,
    calculate_area_km2,
    validate_crs,
)
from uhi.utils.validate import (
    validate_dataarray,
    validate_uhi_values,
    validate_ndvi_values,
    check_data_quality,
)
from uhi.utils.io import save_geotiff, load_geotiff


class TestGeoUtils:
    """Test geospatial utility functions."""

    def test_create_bbox_polygon(self):
        """Test creating polygon from bounding box."""
        bounds = (0, 0, 1, 1)
        polygon = create_bbox_polygon(bounds)
        
        assert polygon.is_valid
        assert polygon.area > 0
        assert polygon.bounds == bounds

    def test_reproject_geometry(self):
        """Test geometry reprojection."""
        from shapely.geometry import Point
        
        point = Point(0, 0)
        reprojected = reproject_geometry(point, "EPSG:4326", "EPSG:3857")
        
        assert reprojected.is_valid
        assert reprojected.geom_type == "Point"

    def test_buffer_geometry(self):
        """Test geometry buffering."""
        from shapely.geometry import Point
        
        point = Point(0, 0)
        buffered = buffer_geometry(point, 1000)  # 1km buffer
        
        assert buffered.is_valid
        assert buffered.geom_type == "Polygon"
        assert buffered.area > 0

    def test_calculate_area_km2(self):
        """Test area calculation."""
        from shapely.geometry import box
        
        # Create a 1 degree x 1 degree box (roughly 111km x 111km)
        polygon = box(0, 0, 1, 1)
        area = calculate_area_km2(polygon)
        
        assert area > 0
        assert area < 15000  # Should be roughly 12,000 km²

    def test_validate_crs(self):
        """Test CRS validation."""
        assert validate_crs("EPSG:4326") is True
        assert validate_crs("EPSG:3857") is True
        assert validate_crs("invalid_crs") is False


class TestValidation:
    """Test validation functions."""

    def test_validate_dataarray(self, sample_dataarray):
        """Test DataArray validation."""
        assert validate_dataarray(sample_dataarray) is True
        
        # Test with invalid data
        invalid_data = np.array([1, 2, 3])
        assert validate_dataarray(xr.DataArray(invalid_data)) is False

    def test_validate_uhi_values(self, sample_uhi_dataarray):
        """Test UHI value validation."""
        assert validate_uhi_values(sample_uhi_dataarray) is True
        
        # Test with out-of-range values
        invalid_uhi = sample_uhi_dataarray.copy()
        invalid_uhi.values = np.full_like(invalid_uhi.values, 50)  # Too high
        assert validate_uhi_values(invalid_uhi) is False

    def test_validate_ndvi_values(self, sample_ndvi_dataarray):
        """Test NDVI value validation."""
        assert validate_ndvi_values(sample_ndvi_dataarray) is True
        
        # Test with out-of-range values
        invalid_ndvi = sample_ndvi_dataarray.copy()
        invalid_ndvi.values = np.full_like(invalid_ndvi.values, 2)  # Too high
        assert validate_ndvi_values(invalid_ndvi) is False

    def test_check_data_quality(self, sample_dataarray):
        """Test data quality check."""
        quality = check_data_quality(sample_dataarray)
        
        assert "total_pixels" in quality
        assert "valid_pixels" in quality
        assert "quality_ratio" in quality
        assert "is_acceptable" in quality
        assert quality["total_pixels"] == 100
        assert quality["is_acceptable"] is True


class TestIO:
    """Test I/O functions."""

    def test_save_load_geotiff(self, sample_dataarray, temp_dir):
        """Test GeoTIFF save and load."""
        filepath = temp_dir / "test.tif"
        
        # Save
        save_geotiff(sample_dataarray, filepath)
        assert filepath.exists()
        
        # Load
        loaded = load_geotiff(filepath)
        assert isinstance(loaded, xr.DataArray)
        assert loaded.shape == sample_dataarray.shape
        np.testing.assert_array_equal(loaded.values, sample_dataarray.values)

    def test_save_geotiff_with_metadata(self, sample_dataarray, temp_dir):
        """Test GeoTIFF save with metadata."""
        filepath = temp_dir / "test_metadata.tif"
        
        # Add metadata
        sample_dataarray.attrs["test_attr"] = "test_value"
        
        # Save
        save_geotiff(sample_dataarray, filepath)
        
        # Load and check metadata
        loaded = load_geotiff(filepath)
        assert loaded.attrs["test_attr"] == "test_value"


class TestIntegration:
    """Integration tests for utility functions."""

    def test_end_to_end_processing(self, sample_dataarray, temp_dir):
        """Test end-to-end data processing workflow."""
        # Create test data
        data = sample_dataarray.copy()
        data.attrs["units"] = "celsius"
        
        # Save
        filepath = temp_dir / "processed.tif"
        save_geotiff(data, filepath)
        
        # Validate
        assert validate_dataarray(data) is True
        assert filepath.exists()
        
        # Load and verify
        loaded = load_geotiff(filepath)
        assert loaded.attrs["units"] == "celsius"
        np.testing.assert_array_equal(loaded.values, data.values)

    def test_data_quality_workflow(self, sample_dataarray):
        """Test data quality assessment workflow."""
        # Check quality
        quality = check_data_quality(sample_dataarray)
        
        # Validate based on quality
        if quality["is_acceptable"]:
            assert validate_dataarray(sample_dataarray) is True
        else:
            pytest.skip("Data quality below threshold")

    @pytest.mark.smoke
    def test_smoke_test_real_data(self):
        """Smoke test with realistic data."""
        # Create realistic UHI data
        x_coords = np.linspace(76.8, 77.4, 100)  # Delhi longitude
        y_coords = np.linspace(28.4, 28.9, 100)  # Delhi latitude
        
        # Create UHI-like data (urban areas warmer)
        data = np.random.rand(100, 100) * 10 - 2  # -2 to 8°C UHI
        
        uhi_data = xr.DataArray(
            data,
            coords={"x": x_coords, "y": y_coords},
            dims=["y", "x"],
            attrs={"units": "celsius", "long_name": "UHI intensity"}
        )
        
        # Validate
        assert validate_uhi_values(uhi_data) is True
        assert validate_dataarray(uhi_data) is True
        
        # Check quality
        quality = check_data_quality(uhi_data)
        assert quality["is_acceptable"] is True
