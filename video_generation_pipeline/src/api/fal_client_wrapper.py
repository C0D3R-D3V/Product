"""
FAL API Client Wrapper
"""
import asyncio
from typing import Optional, Callable, Dict, Any
import fal_client

from src.core.logging_config import get_logger
from src.core.exceptions import FALAPIError

logger = get_logger("fal_client")


class FALClientWrapper:
    """Wrapper for FAL client with enhanced logging"""
    
    def __init__(self):
        self.logger = logger
        self.logger.info("FAL Client Wrapper initialized")
    
    async def upload_file(self, file_path: str) -> str:
        """Upload file to FAL storage"""
        try:
            self.logger.info(f"Uploading file: {file_path}")
            url = await fal_client.upload_file_async(file_path)
            self.logger.info(f"Upload successful: {url[:50]}...")
            return url
        except Exception as e:
            self.logger.error(f"Upload failed: {e}")
            raise FALAPIError(f"File upload failed: {e}")
    
    async def submit_job(
        self,
        endpoint: str,
        arguments: Dict[str, Any],
        progress_callback: Optional[Callable] = None
    ) -> Dict[str, Any]:
        """Submit job to FAL API"""
        try:
            self.logger.info(f"Submitting job to {endpoint}")
            
            handler = await fal_client.submit_async(
                endpoint,
                arguments=arguments
            )
            
            request_id = handler.request_id
            self.logger.info(f"Job submitted - Request ID: {request_id}")
            
            # Stream events if callback provided
            if progress_callback:
                async for event in handler.iter_events(with_logs=True):
                    progress_callback(event)
                    self.logger.debug(f"Event: {event}")
            
            # Get final result
            result = await handler.get()
            self.logger.info(f"Job completed - Request ID: {request_id}")
            
            return {
                "result": result,
                "request_id": request_id
            }
            
        except Exception as e:
            self.logger.error(f"Job submission failed: {e}")
            raise FALAPIError(f"FAL API error: {e}")
    
    async def generate_image_edit(
        self,
        model: str,
        params: Dict[str, Any],
        progress_callback: Optional[Callable] = None
    ) -> Dict[str, Any]:
        """Generate image edit"""
        return await self.submit_job(model, params, progress_callback)
    
    async def generate_video(
        self,
        model: str,
        params: Dict[str, Any],
        progress_callback: Optional[Callable] = None
    ) -> Dict[str, Any]:
        """Generate video"""
        return await self.submit_job(model, params, progress_callback)