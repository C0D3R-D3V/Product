"""
Central Configuration Module
"""
import os
import sys
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

# Fix Windows console encoding
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


@dataclass
class ProjectConfig:
    """Central configuration for the video generation pipeline"""
    
    # Model endpoints
    VIDEO_MODEL_GROK: str = "xai/grok-imagine-video/image-to-video"
    VIDEO_MODEL_VEO_31_FLF: str = "fal-ai/veo3.1/first-last-frame-to-video"
    VIDEO_MODEL_VEO_31_EXTEND: str = "fal-ai/veo3.1/extend-video"
    VIDEO_MODEL_OMNIHUMAN: str = "fal-ai/omni-human"
    VIDEO_MODEL_KLING3: str = "fal-ai/kling-video/o3/pro/image-to-video"
    IMAGE_EDIT_MODEL: str = "fal-ai/bytedance/seedream/v4.5/edit"
    
    # Default generation parameters
    DEFAULT_DURATION: int = 6
    DEFAULT_VEO_DURATION: str = "8s"
    DEFAULT_RESOLUTION: str = "720p"
    DEFAULT_ASPECT_RATIO: str = "9:16"
    DEFAULT_IMAGE_SIZE: str = "auto_2K"
    
    # VEO 3.1 specific
    VEO_SEGMENTS: int = 3
    VEO_EXTEND_DURATION: str = "7s"
    
    # API Configuration
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    OPENROUTER_MODEL: str = "moonshotai/kimi-k2.5"
    
    # File paths
    BASE_DIR: Path = field(default_factory=lambda: Path(__file__).parent)
    OUTPUT_DIR: Path = field(default_factory=lambda: Path("./outputs"))
    TEMP_DIR: Path = field(default_factory=lambda: Path("./temp"))
    PROMPTS_DIR: Path = field(default_factory=lambda: Path("./prompts"))
    LOGS_DIR: Path = field(default_factory=lambda: Path("./logs"))
    AVATARS_DIR: Path = field(default_factory=lambda: Path("./avatars"))
    PRODUCTS_DIR: Path = field(default_factory=lambda: Path("./products"))
    EDITED_IMAGES_DIR: Path = field(default_factory=lambda: Path("./outputs/edited_images"))
    VIDEO_SEGMENTS_DIR: Path = field(default_factory=lambda: Path("./outputs/segments"))
    
    def __post_init__(self):
        """Create necessary directories"""
        for dir_path in [
            self.OUTPUT_DIR, self.TEMP_DIR, self.PROMPTS_DIR, 
            self.LOGS_DIR, self.AVATARS_DIR, self.PRODUCTS_DIR,
            self.EDITED_IMAGES_DIR, self.VIDEO_SEGMENTS_DIR
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)


# Global config instance
config = ProjectConfig()