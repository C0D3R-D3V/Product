"""
Environment Management and Validation
"""
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Dict, Any

from src.core.logging_config import get_logger
from src.core.exceptions import EnvironmentError

logger = get_logger("environment")


class EnvironmentManager:
    """Secure API key and environment management"""
    
    _instance = None
    _config: Dict[str, Any] = {}
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not self._config:
            self._load_all_keys()
    
    def _load_all_keys(self):
        """Load all API keys from environment"""
        self._config = {
            'FAL_KEY': os.getenv("FAL_KEY"),
            'OPENROUTER_API_KEY': os.getenv("OPENROUTER_API_KEY"),
        }
    
    @property
    def fal_key(self) -> Optional[str]:
        return self._config.get('FAL_KEY')
    
    @property
    def openrouter_key(self) -> Optional[str]:
        return self._config.get('OPENROUTER_API_KEY')
    
    @classmethod
    def validate_environment(cls) -> bool:
        """Validate all required environment variables"""
        manager = cls()
        
        logger.info("Validating environment configuration...")
        
        # Check required variables
        if not manager.fal_key:
            logger.error("FAL_KEY not found in environment")
            logger.error("Please set FAL_KEY in .env file")
            return False
        
        masked_fal = manager.fal_key[:8] + "..." + manager.fal_key[-4:] if len(manager.fal_key) > 12 else "***"
        logger.info(f"FAL_KEY loaded: {masked_fal}")
        
        # Check optional variables
        if manager.openrouter_key:
            masked_or = manager.openrouter_key[:8] + "..." + manager.openrouter_key[-4:] if len(manager.openrouter_key) > 12 else "***"
            logger.info(f"OPENROUTER_API_KEY loaded: {masked_or}")
        else:
            logger.warning("OPENROUTER_API_KEY not found - AI script generation disabled")
        
        # Check FFmpeg
        cls._check_ffmpeg()
        
        # Check Python version
        if sys.version_info < (3, 8):
            logger.error("Python 3.8+ required")
            return False
        
        logger.info("Environment validation successful")
        return True
    
    @staticmethod
    def _check_ffmpeg():
        """Check if FFmpeg is available"""
        try:
            result = subprocess.run(
                ['ffmpeg', '-version'], 
                capture_output=True, 
                text=True, 
                timeout=5
            )
            if result.returncode == 0:
                version_line = result.stdout.split('\n')[0]
                logger.info(f"FFmpeg detected: {version_line}")
                return True
            else:
                logger.warning("FFmpeg not responding correctly")
                return False
        except FileNotFoundError:
            logger.warning("FFmpeg not found in PATH - VEO 3.1 stitching will not work")
            return False
        except Exception as e:
            logger.warning(f"FFmpeg check failed: {e}")
            return False


# Global instance
env_manager = EnvironmentManager()