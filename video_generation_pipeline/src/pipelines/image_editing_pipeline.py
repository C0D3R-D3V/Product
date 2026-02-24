"""
Image Editing Pipeline using SeeDream v4.5
"""
import os
from typing import Optional, Callable
from datetime import datetime
from pathlib import Path

import requests

from src.pipelines.base_pipeline import BasePipeline
from src.api.fal_client_wrapper import FALClientWrapper
from src.models.data_models import ImageEditRequest, ImageEditResult
from src.models.enums import ImageSize
from src.core.exceptions import PipelineError

# Import config
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import config


class ImageEditingPipeline(BasePipeline):
    """Image editing pipeline using SeeDream v4.5"""
    
    def __init__(self):
        super().__init__("image_editing")
        self.fal_client = FALClientWrapper()
        self.model_endpoint = config.IMAGE_EDIT_MODEL
        self.logger.info(f"Using model: {self.model_endpoint}")
    
    async def edit_image(
        self,
        request: ImageEditRequest,
        progress_callback: Optional[Callable] = None
    ) -> ImageEditResult:
        """Edit image using SeeDream v4.5"""
        
        self.logger.info(f"Starting image edit: {request.prompt[:50]}...")
        start_time = datetime.now()
        
        try:
            # Submit job
            job_result = await self.fal_client.generate_image_edit(
                self.model_endpoint,
                request.to_fal_params(),
                progress_callback
            )
            
            result_data = job_result["result"]
            request_id = job_result["request_id"]
            
            # Parse result
            edit_result = ImageEditResult.from_fal_response(result_data, request_id)
            
            # Calculate duration
            duration = (datetime.now() - start_time).total_seconds() * 1000
            edit_result.processing_time = duration
            
            # Log operation
            self.log_operation(
                operation="image_edit",
                inputs={
                    "prompt": request.prompt,
                    "image_count": len(request.image_urls),
                    "image_size": request.image_size.value
                },
                outputs={
                    "image_url": edit_result.image_url,
                    "request_id": request_id
                },
                duration_ms=duration
            )
            
            self.logger.info(f"Image edit complete in {duration:.0f}ms")
            return edit_result
            
        except Exception as e:
            self.logger.error(f"Image editing failed: {e}")
            raise PipelineError(f"Editing failed: {e}")
    
    async def download_and_save(
        self,
        image_url: str,
        save_path: str
    ) -> str:
        """Download image from URL and save locally"""
        try:
            self.logger.info(f"Downloading image to: {save_path}")
            
            response = requests.get(image_url, timeout=30)
            response.raise_for_status()
            
            # Ensure directory exists
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            
            with open(save_path, 'wb') as f:
                f.write(response.content)
            
            self.logger.info(f"Image saved: {save_path}")
            return save_path
            
        except Exception as e:
            self.logger.error(f"Image download failed: {e}")
            raise PipelineError(f"Download failed: {e}")
    
    async def process(
        self,
        avatar_path: str,
        product_path: str,
        edit_prompt: str,
        **kwargs
    ) -> ImageEditResult:
        """Convenience method for avatar+product composition"""
        
        self.logger.info("Processing avatar+product composition")
        
        # Upload images
        avatar_url = await self.fal_client.upload_file(avatar_path)
        product_url = await self.fal_client.upload_file(product_path)
        
        # Create request
        request = ImageEditRequest(
            prompt=edit_prompt,
            image_urls=[avatar_url, product_url],
            image_size=kwargs.get('image_size', ImageSize.AUTO_2K),
            seed=kwargs.get('seed'),
            enable_safety_checker=kwargs.get('enable_safety', True)
        )
        
        # Edit
        result = await self.edit_image(request)
        
        # Download if local path requested
        if kwargs.get('download', True):
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            local_path = config.EDITED_IMAGES_DIR / f"composed_{timestamp}.png"
            result.local_path = await self.download_and_save(
                result.image_url,
                str(local_path)
            )
        
        return result