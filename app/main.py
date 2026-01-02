from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import sessions, stories

app = FastAPI(
    title="Kairos POC",
    description="Transform League VODs into publishable shorts",
    version="0.1.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routers
app.include_router(sessions.router)
app.include_router(stories.router)


@app.get("/")
def root():
    """Health check endpoint."""
    return {
        "service": "Kairos POC",
        "status": "running",
        "version": "0.1.0"
    }


@app.get("/health")
def health():
    """Detailed health check."""
    return {
        "status": "healthy",
        "services": {
            "M0": "implemented",
            "M2": "implemented",
            "M5": "implemented",
            "M9": "implemented",
            "M10": "implemented",
            "M8": "implemented"
        }
    }


@app.get("/debug/config")
def debug_config():
    """Debug endpoint to check loaded configuration."""
    from app.config import settings
    return {
        "riot_api_key_prefix": settings.riot_api_key[:20] + "..." if settings.riot_api_key else "NOT SET",
        "riot_region": settings.riot_region,
        "environment": settings.environment
    }
