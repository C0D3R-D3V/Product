#!/usr/bin/env python3
"""
Video Generation Pipeline - Two-Stage Workflow
Stage 1: Image Composition | Stage 2: Video Generation
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.core.logging_config import setup_logging
from src.core.environment import EnvironmentManager
from src.pipelines.image_editing_pipeline import ImageEditingPipeline
from src.pipelines.video_generation_pipeline import VideoGenerationPipeline
from src.api.openrouter_client import OpenRouterClient
from src.interface.gradio_interface import create_gradio_interface

# Setup logging first
logger = setup_logging()


def initialize():
    """Initialize all components"""
    
    logger.info("=" * 80)
    logger.info("AI Video Production Pipeline - Two Stage Workflow")
    logger.info("Stage 1: Image Composition → Stage 2: Video Generation")
    logger.info("=" * 80)
    
    # Validate (FAL required, OpenRouter optional)
    if not EnvironmentManager.validate_environment():
        logger.error("Environment validation failed")
        print("\n❌ Setup Error:")
        print("Required: FAL_KEY in .env file")
        print("Optional: OPENROUTER_API_KEY for AI script generation")
        print("Install: FFmpeg for video stitching")
        sys.exit(1)
    
    # Initialize pipelines
    image_pipeline = ImageEditingPipeline()
    video_pipeline = VideoGenerationPipeline()
    
    # Optional script generator
    script_gen = None
    env = EnvironmentManager()
    if env.openrouter_key:
        try:
            script_gen = OpenRouterClient()
            logger.info("AI script generation enabled (Kimi K2.5)")
        except Exception as e:
            logger.warning(f"Script generator init failed: {e}")
    else:
        logger.info("Running without AI script generation (manual mode)")
    
    return image_pipeline, video_pipeline, script_gen


def main():
    try:
        image_pipe, video_pipe, script_gen = initialize()
        
        demo = create_gradio_interface(image_pipe, video_pipe, script_gen)
        
        logger.info("Launching server at http://localhost:7860")
        demo.launch(
            server_name="0.0.0.0",
            server_port=7860,
            share=False,
            debug=False,
            show_error=True
        )
        
    except KeyboardInterrupt:
        logger.info("Shutdown requested")
    except Exception as e:
        logger.exception("Fatal error")
        raise


if __name__ == "__main__":
    main()