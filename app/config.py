"""Configuration management using pydantic-settings."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Database
    database_url: str
    db_pool_size: int = 5
    db_max_overflow: int = 10
    
    # API Keys
    openai_api_key: str = ""
    riot_api_key: str = ""
    
    # Riot API
    riot_region: str = "americas"  # americas, asia, europe, sea
    riot_api_timeout_sec: int = 30
    
    # Directories
    upload_dir: str = "./data/uploads"
    output_dir: str = "./data/outputs"
    assets_dir: str = "./assets"
    
    # Application
    environment: str = "development"
    log_level: str = "INFO"
    
    # LLM Configuration
    llm_model: str = "gpt-4o-mini"  # Default model for cheap operations
    
    # Module-specific LLM settings
    ideation_model: str = "gpt-4o"  # P1: Upgraded for better story discovery
    ideation_temperature: float = 0.7  # P1: Reduced for consistency
    ideation_timeout_sec: int = 90  # Extended for complex prompts
    caption_gen_model: str = "gpt-4o-mini"  # Lower stakes, cheaper model OK
    caption_gen_temperature: float = 0.5
    effects_model: str = "gpt-4o"
    effects_temperature: float = 0.6
    
    # Story constraints
    min_story_duration_sec: int = 20
    max_story_duration_sec: int = 60
    min_stories_per_session: int = 3
    max_stories_per_session: int = 10
    
    # FFmpeg
    ffmpeg_timeout: int = 300
    
    # Captions
    caption_download_timeout_sec: int = 60
    min_vod_duration_sec: int = 300
    min_caption_words: int = 50
    
    # Stream Layout Analysis
    face_detection_confidence: float = 0.5
    
    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False
    )
    
    @property
    def RIOT_API_KEY(self) -> str:
        """Alias for riot_api_key (uppercase for compatibility)."""
        return self.riot_api_key
    
    @property
    def RIOT_REGION(self) -> str:
        """Alias for riot_region (uppercase for compatibility)."""
        return self.riot_region
    
    @property
    def LLM_MODEL(self) -> str:
        """Alias for llm_model (uppercase for compatibility)."""
        return self.llm_model


# Global settings instance
settings = Settings()

