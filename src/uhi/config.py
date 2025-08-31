"""Configuration management for UHI project."""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Config:
    """Configuration class for UHI project."""

    # Google Earth Engine Configuration
    GEE_SERVICE_ACCOUNT: Optional[str] = os.getenv("GEE_SERVICE_ACCOUNT")
    GEE_PRIVATE_KEY_PATH: Optional[str] = os.getenv("GEE_PRIVATE_KEY_PATH")
    GEE_PROJECT_ID: Optional[str] = os.getenv("GEE_PROJECT_ID")

    # Data Processing Configuration
    START_DATE: str = os.getenv("START_DATE", "2024-06-01")
    END_DATE: str = os.getenv("END_DATE", "2024-08-31")
    TARGET_RES_M: int = int(os.getenv("TARGET_RES_M", "1000"))
    BUFFER_M: int = int(os.getenv("BUFFER_M", "500"))
    R_KM: int = int(os.getenv("R_KM", "10"))

    # Output Configuration
    ARTIFACT_DIR: Path = Path(os.getenv("ARTIFACT_DIR", "artifacts"))
    CACHE_DIR: Path = Path(os.getenv("CACHE_DIR", ".cache"))

    # API Configuration
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))
    API_RELOAD: bool = os.getenv("API_RELOAD", "true").lower() == "true"

    # Local Data Sources (fallback)
    AWS_ACCESS_KEY_ID: Optional[str] = os.getenv("AWS_ACCESS_KEY_ID")
    AWS_SECRET_ACCESS_KEY: Optional[str] = os.getenv("AWS_SECRET_ACCESS_KEY")
    PLANETARY_COMPUTER_SAS_TOKEN: Optional[str] = os.getenv("PLANETARY_COMPUTER_SAS_TOKEN")

    # UHI Computation Parameters
    URBAN_IMPERVIOUS_THRESHOLD: float = float(os.getenv("URBAN_IMPERVIOUS_THRESHOLD", "0.3"))
    RURAL_NDVI_THRESHOLD: float = float(os.getenv("RURAL_NDVI_THRESHOLD", "0.1"))
    DESERT_NDVI_THRESHOLD: float = float(os.getenv("DESERT_NDVI_THRESHOLD", "0.05"))
    DESERT_POPULATION_THRESHOLD: float = float(os.getenv("DESERT_POPULATION_THRESHOLD", "0.01"))
    DESERT_IMPERVIOUS_THRESHOLD: float = float(os.getenv("DESERT_IMPERVIOUS_THRESHOLD", "0.01"))

    # ML Model Configuration
    RANDOM_STATE: int = int(os.getenv("RANDOM_STATE", "42"))
    TEST_SIZE: float = float(os.getenv("TEST_SIZE", "0.2"))
    N_ESTIMATORS: int = int(os.getenv("N_ESTIMATORS", "100"))
    MAX_DEPTH: int = int(os.getenv("MAX_DEPTH", "10"))

    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FORMAT: str = os.getenv("LOG_FORMAT", "%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    def __post_init__(self) -> None:
        """Create directories after initialization."""
        self.ARTIFACT_DIR.mkdir(exist_ok=True)
        self.CACHE_DIR.mkdir(exist_ok=True)
        
        # Create subdirectories
        (self.ARTIFACT_DIR / "uhi").mkdir(exist_ok=True)
        (self.ARTIFACT_DIR / "importance").mkdir(exist_ok=True)
        (self.ARTIFACT_DIR / "highway").mkdir(exist_ok=True)
        (self.ARTIFACT_DIR / "model").mkdir(exist_ok=True)

    @property
    def gee_configured(self) -> bool:
        """Check if Google Earth Engine is configured."""
        return bool(self.GEE_SERVICE_ACCOUNT and self.GEE_PRIVATE_KEY_PATH)

    @property
    def aws_configured(self) -> bool:
        """Check if AWS is configured for local fallback."""
        return bool(self.AWS_ACCESS_KEY_ID and self.AWS_SECRET_ACCESS_KEY)


# Global configuration instance
config = Config()
