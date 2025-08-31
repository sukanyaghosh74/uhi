# Global Urban Heat Island (UHI) Map

A production-ready system for computing and serving Global Urban Heat Island maps using satellite data and machine learning.

## Overview

This project provides a complete pipeline for:
- **Data Ingestion**: Google Earth Engine (primary) and local fallback sources
- **UHI Computation**: Urban vs. rural temperature difference analysis
- **Machine Learning**: Random Forest models for UHI prediction
- **API Services**: FastAPI endpoints for data access
- **Export**: GeoTIFF and Cloud Optimized GeoTIFF (COG) generation

## Features

- 🌍 **Global Coverage**: Process worldwide urban areas
- 🛰️ **Multi-source Data**: GEE + local fallback (Landsat, MODIS, WorldCover)
- 🤖 **ML-powered**: Random Forest models with feature importance
- 🚗 **Highway Analysis**: Specialized highway heat island mapping
- 📊 **API Access**: RESTful endpoints for data retrieval
- 🐳 **Containerized**: Docker and docker-compose support
- 🧪 **Tested**: Comprehensive test suite with real data validation

## Quick Start

### Prerequisites

- Python 3.11+
- Poetry
- GDAL libraries
- Google Earth Engine account (optional, local fallback available)

### Installation

```bash
# Clone repository
git clone https://github.com/sukanyaghosh74/uhi.git
cd uhi

# Install dependencies
make install-dev

# Setup environment
cp .env.example .env
# Edit .env with your configuration

# Run complete pipeline
make all
```

### Docker

```bash
# Build and run with docker-compose
make docker-compose-up

# Or build and run manually
make docker-build
make docker-run
```

## Usage

### Command Line Interface

```bash
# Complete pipeline
poetry run uhi all

# Individual steps
poetry run uhi fetch --mode gee --aoi global
poetry run uhi compute
poetry run uhi train
poetry run uhi predict
poetry run uhi highway

# API server
poetry run uhi serve
```

### API Endpoints

```bash
# Global UHI map
curl http://localhost:8000/uhi/global-map

# Factor importance
curl http://localhost:8000/uhi/factor-importance

# Highway heat island
curl http://localhost:8000/uhi/highway-map

# Static files
curl http://localhost:8000/static/uhi/global_uhi_map.tif
```

## Data Sources

### Primary (Google Earth Engine)
- **LST**: MODIS MOD11A2, Landsat 8/9
- **Vegetation**: NDVI from Landsat/Sentinel-2
- **Albedo**: MODIS MCD43A3
- **Elevation**: SRTM
- **Impervious**: GAIA
- **Land Cover**: ESA WorldCover
- **Population**: WorldPop
- **Nighttime Lights**: VIIRS

### Fallback (Local)
- **Landsat**: AWS Open Data
- **MODIS**: LP DAAC via Planetary Computer
- **WorldCover**: ESA download
- **SRTM**: NASA download
- **WorldPop**: Direct download

## UHI Definition

Urban Heat Island intensity is calculated as:

```
UHI = LST_urban_pixel - mean(LST_rural_pixels_within_R)
```

Where:
- `R = 5-10 km` (configurable buffer)
- Rural pixels: NDVI > 0.1, impervious < 0.3
- Desert rejection: NDVI < 0.05 AND population < 0.01 AND impervious < 0.01

## Output Contracts

### GeoTIFF Files
- **Projection**: EPSG:4326 (WGS84)
- **Resolution**: 1000m (global), 30m (AOI)
- **Values**: UHI intensity in °C
- **Format**: Cloud Optimized GeoTIFF (COG)

### API Responses
```json
{
  "status": "success",
  "data": {
    "uhi_intensity": 5.2,
    "confidence": 0.85,
    "timestamp": "2024-01-15T10:30:00Z"
  }
}
```

## Project Structure

```
uhi/
├── src/uhi/
│   ├── api/           # FastAPI endpoints
│   ├── cli/           # Command line interface
│   ├── config/        # Configuration management
│   ├── data/          # Data ingestion (GEE + local)
│   ├── features/      # Feature extraction
│   ├── model/         # ML models
│   ├── pipeline/      # Processing pipeline
│   └── utils/         # Utilities
├── tests/             # Test suite
├── artifacts/         # Output files
├── .github/           # GitHub Actions
├── docker-compose.yml  # Container orchestration
├── Dockerfile         # Container definition
├── Makefile          # Build automation
└── pyproject.toml    # Project configuration
```

## Configuration

Key environment variables:

```bash
# GEE Configuration
GEE_SERVICE_ACCOUNT=your-service-account@project.iam.gserviceaccount.com
GEE_PRIVATE_KEY_PATH=path/to/private-key.json

# Data Processing
START_DATE=2024-06-01
END_DATE=2024-08-31
TARGET_RES_M=1000
R_KM=10

# UHI Parameters
URBAN_IMPERVIOUS_THRESHOLD=0.3
RURAL_NDVI_THRESHOLD=0.1
DESERT_NDVI_THRESHOLD=0.05
```

## Development

### Setup Development Environment

```bash
make setup-dev
```

### Running Tests

```bash
# All tests
make test

# With coverage
poetry run pytest --cov=src --cov-report=html

# Specific test
poetry run pytest tests/test_pipeline.py::test_uhi_computation
```

### Code Quality

```bash
# Format code
make format

# Lint code
make lint

# Type checking
poetry run mypy src
```

### Pre-commit Hooks

```bash
# Install hooks
poetry run pre-commit install

# Run manually
make pre-commit
```

## Deployment

### Production

```bash
# Build production image
make docker-build

# Deploy with docker-compose
make docker-compose-up
```

### Monitoring

```bash
# Health check
make health

# View logs
make logs
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Run the test suite
6. Submit a pull request

### Development Guidelines

- Follow PEP 8 style guide
- Add type hints to all functions
- Write docstrings for all public APIs
- Include tests for new features
- Update documentation as needed

## Testing

The test suite includes:

- **Unit Tests**: Individual component testing
- **Integration Tests**: End-to-end pipeline testing
- **Smoke Tests**: Real data validation
- **API Tests**: Endpoint functionality
- **Data Validation**: Output contract verification

Run tests with:

```bash
# All tests
poetry run pytest

# Specific category
poetry run pytest tests/unit/
poetry run pytest tests/integration/

# With real data
poetry run pytest tests/smoke/ -m "smoke"
```

## Performance

### Optimization Strategies

- **Tiling**: Large datasets processed in tiles
- **Caching**: Intermediate results cached
- **Parallel Processing**: Multi-core data processing
- **Memory Management**: Efficient data structures
- **COG**: Cloud-optimized GeoTIFF for web serving

### Benchmarks

- **Global Processing**: ~2 hours (1000m resolution)
- **AOI Processing**: ~30 minutes (30m resolution)
- **API Response**: <100ms for cached data
- **Memory Usage**: <8GB for global processing

## Troubleshooting

### Common Issues

1. **GDAL Installation**
   ```bash
   # Ubuntu/Debian
   sudo apt-get install gdal-bin libgdal-dev
   
   # macOS
   brew install gdal
   ```

2. **GEE Authentication**
   ```bash
   # Service account
   export GOOGLE_APPLICATION_CREDENTIALS=path/to/key.json
   
   # User authentication
   earthengine authenticate
   ```

3. **Memory Issues**
   ```bash
   # Reduce tile size
   export TILE_SIZE=256
   
   # Use swap
   sudo fallocate -l 8G /swapfile
   sudo chmod 600 /swapfile
   sudo mkswap /swapfile
   sudo swapon /swapfile
   ```

### Debug Mode

```bash
# Enable debug logging
export LOG_LEVEL=DEBUG

# Run with verbose output
poetry run uhi all --verbose
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Google Earth Engine for satellite data access
- ESA for WorldCover land cover data
- NASA for SRTM elevation data
- WorldPop for population data
- OpenStreetMap for road network data

## Citation

If you use this software in your research, please cite:

```bibtex
@software{uhi2024,
  title={Global Urban Heat Island Map},
  author={UHI Team},
  year={2024},
  url={https://github.com/your-org/uhi}
}
```

## Support

- **Issues**: [GitHub Issues](https://github.com/sukanyaghosh74/uhi/issues)
- **Discussions**: [GitHub Discussions](https://github.com/sukanyaghosh74/uhi/discussions)
- **Documentation**: [Wiki](https://github.com/sukanyaghosh74/uhi/wiki)
- **Email**: sukanyaghosh2006@gmail.com
