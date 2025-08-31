"""FastAPI server for UHI project."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ..config import config
from ..utils.logging import get_logger
from . import routes, static_mount

logger = get_logger(__name__)

# Create FastAPI app
app = FastAPI(
    title="UHI API",
    description="Global Urban Heat Island Map API",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routes
app.include_router(routes.router, prefix="/api/v1")

# Mount static files
static_mount.mount_static_files(app)


@app.on_event("startup")
async def startup_event():
    """Startup event handler."""
    logger.info("Starting UHI API server")
    
    # Ensure artifact directories exist
    for subdir in ["uhi", "highway", "importance", "model"]:
        (config.ARTIFACT_DIR / subdir).mkdir(exist_ok=True)
    
    logger.info("UHI API server started successfully")


@app.on_event("shutdown")
async def shutdown_event():
    """Shutdown event handler."""
    logger.info("Shutting down UHI API server")


# Root redirect to docs
@app.get("/")
async def root():
    """Root endpoint that redirects to docs."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/docs")


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "uhi.api.server:app",
        host=config.API_HOST,
        port=config.API_PORT,
        reload=config.API_RELOAD,
    )
