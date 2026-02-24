"""
Image Processing Utilities
"""
import base64
import mimetypes
from pathlib import Path
from typing import Tuple, Optional
from PIL import Image

from src.core.logging_config import get_logger
from src.core.exceptions import ImageProcessingError

logger = get_logger("image_processor")


class ImageProcessor:
    """Image processing utilities"""
    
    @staticmethod
    def encode_to_base64(image_path: str) -> Tuple[str, str]:
        """Convert image to base64 data URI"""
        try:
            mime_type, _ = mimetypes.guess_type(image_path)
            if not mime_type:
                mime_type = "image/jpeg"
            
            with open(image_path, 'rb') as f:
                image_data = f.read()
            
            base64_data = base64.b64encode(image_data).decode('utf-8')
            data_uri = f"data:{mime_type};base64,{base64_data}"
            
            logger.debug(f"Encoded {Path(image_path).name} to base64")
            return data_uri, mime_type
            
        except Exception as e:
            logger.error(f"Base64 encoding failed: {e}")
            raise ImageProcessingError(f"Encoding failed: {e}")
    
    @staticmethod
    def get_image_dimensions(image_path: str) -> Tuple[int, int]:
        """Get image width and height"""
        try:
            with Image.open(image_path) as img:
                return img.size
        except Exception as e:
            logger.error(f"Could not get image dimensions: {e}")
            raise ImageProcessingError(f"Failed to read image: {e}")
    
    @staticmethod
    def resize_image(
        input_path: str,
        output_path: str,
        target_size: Tuple[int, int],
        maintain_aspect: bool = True
    ) -> str:
        """Resize image to target dimensions"""
        try:
            with Image.open(input_path) as img:
                if maintain_aspect:
                    img.thumbnail(target_size, Image.Resampling.LANCZOS)
                else:
                    img = img.resize(target_size, Image.Resampling.LANCZOS)
                img.save(output_path)
            
            logger.info(f"Resized image saved: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Image resize failed: {e}")
            raise ImageProcessingError(f"Resize failed: {e}")