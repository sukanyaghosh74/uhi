"""Command-line interface for UHI project."""

import sys
from pathlib import Path
from typing import Optional

import typer
from typer import Option

from . import __version__
from .config import config
from .data.gee import GEEDataCollector, create_delhi_aoi, create_global_aoi
from .data.local_ingest import LocalDataCollector, create_delhi_bounds, create_global_bounds
from .features.urban_masks import UrbanMaskProcessor
from .features.vegetation import VegetationFeatures
from .model.sampling import UHISampler
from .model.train import UHITrainer
from .model.predict import UHIPredictor
from .pipeline.compute_uhi import UHIComputer
from .pipeline.highway_uhi import HighwayUHIProcessor
from .pipeline.export import ExportProcessor
from .utils.logging import setup_logging

app = typer.Typer(
    name="uhi",
    help="Global Urban Heat Island (UHI) Map computation and API",
    add_completion=False,
)

# Setup logging
logger = setup_logging()


@app.command()
def version():
    """Show version information."""
    typer.echo(f"UHI version {__version__}")


@app.command()
def fetch(
    mode: str = Option("local", "--mode", "-m", help="Data source mode: 'gee' or 'local'"),
    aoi: str = Option("delhi", "--aoi", "-a", help="Area of interest: 'delhi' or 'global'"),
    start_date: str = Option(None, "--start", "-s", help="Start date (YYYY-MM-DD)"),
    end_date: str = Option(None, "--end", "-e", help="End date (YYYY-MM-DD)"),
):
    """Fetch data from GEE or local sources."""
    try:
        start_date = start_date or config.START_DATE
        end_date = end_date or config.END_DATE
        
        if mode == "gee":
            if not config.gee_configured:
                typer.echo("GEE not configured. Please set GEE_SERVICE_ACCOUNT and GEE_PRIVATE_KEY_PATH in .env")
                raise typer.Exit(1)
            
            collector = GEEDataCollector()
            
            if aoi == "delhi":
                aoi_geom = create_delhi_aoi()
                resolution = 30
            else:
                aoi_geom = create_global_aoi()
                resolution = config.TARGET_RES_M
            
            # Get data
            data = collector.get_aoi_data(aoi_geom, start_date, end_date, resolution)
            
            # Export to cache
            for name, image in data.items():
                output_path = config.CACHE_DIR / f"{name}.tif"
                collector.export_to_geotiff(image, output_path, aoi_geom, resolution)
            
            typer.echo(f"Fetched {len(data)} data layers from GEE")
            
        elif mode == "local":
            collector = LocalDataCollector()
            
            if aoi == "delhi":
                bounds = create_delhi_bounds()
                resolution = 30
            else:
                bounds = create_global_bounds()
                resolution = config.TARGET_RES_M
            
            # Get data
            data_files = collector.get_aoi_data_local(bounds, start_date, end_date, resolution)
            
            typer.echo(f"Fetched {len(data_files)} data files from local sources")
            
        else:
            typer.echo(f"Invalid mode: {mode}. Use 'gee' or 'local'")
            raise typer.Exit(1)
            
    except Exception as e:
        typer.echo(f"Error fetching data: {e}")
        raise typer.Exit(1)


@app.command()
def compute(
    lst_path: str = Option(None, "--lst", help="Land surface temperature file path"),
    urban_mask_path: str = Option(None, "--urban-mask", help="Urban mask file path"),
    rural_mask_path: str = Option(None, "--rural-mask", help="Rural mask file path"),
    output_path: str = Option(None, "--output", "-o", help="Output UHI file path"),
    r_km: float = Option(None, "--r-km", help="Radius for rural mean computation (km)"),
):
    """Compute UHI from LST and masks."""
    try:
        # Use default paths if not provided
        if lst_path is None:
            lst_path = config.CACHE_DIR / "lst.tif"
        if urban_mask_path is None:
            urban_mask_path = config.CACHE_DIR / "urban_mask.tif"
        if rural_mask_path is None:
            rural_mask_path = config.CACHE_DIR / "rural_mask.tif"
        if output_path is None:
            output_path = config.ARTIFACT_DIR / "uhi" / "global_uhi_map.tif"
        
        # Compute UHI
        computer = UHIComputer()
        result = computer.process_uhi_pipeline(
            lst_path, urban_mask_path, rural_mask_path, output_path, r_km
        )
        
        typer.echo(f"Computed UHI: {output_path}")
        typer.echo(f"Statistics: {result['statistics']}")
        
    except Exception as e:
        typer.echo(f"Error computing UHI: {e}")
        raise typer.Exit(1)


@app.command()
def train(
    samples_path: str = Option(None, "--samples", help="Samples CSV file path"),
    model_output_path: str = Option(None, "--model", help="Model output path"),
    importance_output_path: str = Option(None, "--importance", help="Importance output path"),
    feature_names: Optional[str] = Option(None, "--features", help="Comma-separated feature names"),
):
    """Train UHI prediction model."""
    try:
        # Use default paths if not provided
        if samples_path is None:
            samples_path = config.CACHE_DIR / "samples.csv"
        if model_output_path is None:
            model_output_path = config.ARTIFACT_DIR / "model" / "uhi_rf.joblib"
        if importance_output_path is None:
            importance_output_path = config.ARTIFACT_DIR / "importance" / "factor_importance"
        
        # Parse feature names
        feature_list = None
        if feature_names:
            feature_list = [f.strip() for f in feature_names.split(",")]
        
        # Train model
        trainer = UHITrainer()
        result = trainer.train_uhi_model(
            samples_path, model_output_path, importance_output_path, feature_list
        )
        
        typer.echo(f"Trained model: {model_output_path}")
        typer.echo(f"Feature importance: {importance_output_path}.json")
        
    except Exception as e:
        typer.echo(f"Error training model: {e}")
        raise typer.Exit(1)


@app.command()
def predict(
    model_path: str = Option(None, "--model", help="Trained model path"),
    feature_paths: Optional[str] = Option(None, "--features", help="Comma-separated feature file paths"),
    output_path: str = Option(None, "--output", "-o", help="Output predicted UHI path"),
    feature_names: Optional[str] = Option(None, "--feature-names", help="Comma-separated feature names"),
):
    """Predict UHI using trained model."""
    try:
        # Use default paths if not provided
        if model_path is None:
            model_path = config.ARTIFACT_DIR / "model" / "uhi_rf.joblib"
        if output_path is None:
            output_path = config.ARTIFACT_DIR / "uhi" / "predicted_uhi.tif"
        
        # Parse feature paths
        feature_dict = {}
        if feature_paths:
            for item in feature_paths.split(","):
                if "=" in item:
                    name, path = item.split("=", 1)
                    feature_dict[name.strip()] = path.strip()
        
        # Parse feature names
        feature_list = None
        if feature_names:
            feature_list = [f.strip() for f in feature_names.split(",")]
        
        # Predict UHI
        predictor = UHIPredictor()
        result = predictor.predict_uhi_pipeline(
            model_path, feature_dict, output_path, feature_list
        )
        
        typer.echo(f"Predicted UHI: {output_path}")
        
    except Exception as e:
        typer.echo(f"Error predicting UHI: {e}")
        raise typer.Exit(1)


@app.command()
def highway(
    uhi_path: str = Option(None, "--uhi", help="UHI file path"),
    bounds: Optional[str] = Option(None, "--bounds", help="Bounding box (minx,miny,maxx,maxy)"),
    output_path: str = Option(None, "--output", "-o", help="Output highway UHI path"),
    road_types: Optional[str] = Option(None, "--road-types", help="Comma-separated road types"),
    buffer_distance: Optional[float] = Option(None, "--buffer", help="Buffer distance (m)"),
):
    """Compute highway UHI."""
    try:
        # Use default paths if not provided
        if uhi_path is None:
            uhi_path = config.ARTIFACT_DIR / "uhi" / "global_uhi_map.tif"
        if output_path is None:
            output_path = config.ARTIFACT_DIR / "highway" / "highway_uhi_map.tif"
        
        # Parse bounds
        bounds_tuple = None
        if bounds:
            bounds_tuple = tuple(float(x) for x in bounds.split(","))
        else:
            # Use Delhi bounds as default
            bounds_tuple = create_delhi_bounds()
        
        # Parse road types
        road_types_list = None
        if road_types:
            road_types_list = [t.strip() for t in road_types.split(",")]
        
        # Compute highway UHI
        processor = HighwayUHIProcessor()
        result = processor.process_highway_uhi_pipeline(
            uhi_path, bounds_tuple, output_path, road_types_list, buffer_distance
        )
        
        typer.echo(f"Computed highway UHI: {output_path}")
        
    except Exception as e:
        typer.echo(f"Error computing highway UHI: {e}")
        raise typer.Exit(1)


@app.command()
def export_cog(
    input_path: str = Option(..., "--input", "-i", help="Input GeoTIFF file path"),
    output_path: Optional[str] = Option(None, "--output", "-o", help="Output COG file path"),
):
    """Export GeoTIFF to Cloud Optimized GeoTIFF (COG)."""
    try:
        if output_path is None:
            input_path_obj = Path(input_path)
            output_path = input_path_obj.parent / f"{input_path_obj.stem}_cog.tif"
        
        # Create COG
        processor = ExportProcessor()
        processor.create_cog_from_geotiff(input_path, output_path)
        
        typer.echo(f"Created COG: {output_path}")
        
    except Exception as e:
        typer.echo(f"Error creating COG: {e}")
        raise typer.Exit(1)


@app.command()
def all(
    mode: str = Option("local", "--mode", "-m", help="Data source mode: 'gee' or 'local'"),
    aoi: str = Option("delhi", "--aoi", "-a", help="Area of interest: 'delhi' or 'global'"),
    start_date: str = Option(None, "--start", "-s", help="Start date (YYYY-MM-DD)"),
    end_date: str = Option(None, "--end", "-e", help="End date (YYYY-MM-DD)"),
):
    """Run complete UHI pipeline end-to-end."""
    try:
        typer.echo("Starting complete UHI pipeline...")
        
        # Step 1: Fetch data
        typer.echo("Step 1: Fetching data...")
        fetch(mode, aoi, start_date, end_date)
        
        # Step 2: Compute UHI
        typer.echo("Step 2: Computing UHI...")
        compute()
        
        # Step 3: Train model
        typer.echo("Step 3: Training model...")
        train()
        
        # Step 4: Predict UHI
        typer.echo("Step 4: Predicting UHI...")
        predict()
        
        # Step 5: Compute highway UHI
        typer.echo("Step 5: Computing highway UHI...")
        highway()
        
        # Step 6: Export artifacts
        typer.echo("Step 6: Exporting artifacts...")
        processor = ExportProcessor()
        processor.export_all_artifacts(
            config.ARTIFACT_DIR / "uhi" / "global_uhi_map.tif",
            config.ARTIFACT_DIR / "highway" / "highway_uhi_map.tif",
        )
        
        typer.echo("Complete UHI pipeline finished successfully!")
        typer.echo(f"Artifacts available in: {config.ARTIFACT_DIR}")
        
    except Exception as e:
        typer.echo(f"Error in complete pipeline: {e}")
        raise typer.Exit(1)


@app.command()
def serve(
    host: str = Option(None, "--host", help="Host to bind to"),
    port: int = Option(None, "--port", help="Port to bind to"),
    reload: bool = Option(None, "--reload", help="Enable auto-reload"),
):
    """Serve the UHI API."""
    try:
        import uvicorn
        
        host = host or config.API_HOST
        port = port or config.API_PORT
        reload = reload if reload is not None else config.API_RELOAD
        
        typer.echo(f"Starting UHI API server on {host}:{port}")
        uvicorn.run(
            "uhi.api.server:app",
            host=host,
            port=port,
            reload=reload,
        )
        
    except Exception as e:
        typer.echo(f"Error starting API server: {e}")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
