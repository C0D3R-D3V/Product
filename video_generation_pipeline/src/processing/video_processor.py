"""
Video Processing Utilities
FFmpeg operations and video manipulation
"""
import os
import asyncio
import tempfile
import subprocess
import shutil
from pathlib import Path
from typing import List, Optional, Tuple
import requests

from src.core.logging_config import get_logger
from src.core.exceptions import FFmpegError, VideoProcessingError

logger = get_logger("video_processor")


class VideoProcessor:
    """Video processing utilities including FFmpeg operations"""
    
    RESOLUTION_MAP = {
        "480p": (854, 480),
        "720p": (1280, 720),
        "1080p": (1920, 1080),
        "4k": (3840, 2160)
    }
    
    def __init__(self):
        self.logger = logger
        self._ffmpeg_available = self._check_ffmpeg()
    
    def _check_ffmpeg(self) -> bool:
        """Check if FFmpeg is available"""
        try:
            result = subprocess.run(
                ['ffmpeg', '-version'],
                capture_output=True,
                text=True,
                timeout=5
            )
            return result.returncode == 0
        except:
            return False
    
    def download_video(
        self,
        video_url: str,
        output_path: str,
        timeout: int = 120
    ) -> str:
        """Download video from URL to local path"""
        try:
            self.logger.info(f"Downloading video from: {video_url[:50]}...")
            
            response = requests.get(video_url, timeout=timeout, stream=True)
            response.raise_for_status()
            
            downloaded = 0
            with open(output_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
            
            size_mb = downloaded / (1024 * 1024)
            self.logger.info(f"Downloaded: {output_path} ({size_mb:.2f} MB)")
            return output_path
            
        except Exception as e:
            self.logger.error(f"Video download failed: {e}")
            raise VideoProcessingError(f"Download failed: {e}")
    
    async def download_video_async(
        self,
        video_url: str,
        output_path: str
    ) -> str:
        """Async wrapper for video download"""
        return await asyncio.to_thread(self.download_video, video_url, output_path)
    
    def stitch_videos(
        self,
        video_paths: List[str],
        output_path: str,
        target_resolution: str = "720p"
    ) -> str:
        """Stitch multiple video segments using FFmpeg"""
        
        if not self._ffmpeg_available:
            raise FFmpegError("FFmpeg not available")
        
        if not video_paths:
            raise ValueError("No video paths provided")
        
        if len(video_paths) == 1:
            shutil.copy(video_paths[0], output_path)
            return output_path
        
        try:
            self.logger.info(f"Stitching {len(video_paths)} segments -> {output_path}")
            
            # Create concat file
            with tempfile.NamedTemporaryFile(
                mode='w',
                suffix='.txt',
                delete=False
            ) as concat_file:
                
                for video_path in video_paths:
                    abs_path = os.path.abspath(video_path).replace('\\', '/')
                    concat_file.write(f"file '{abs_path}'\n")
                concat_file_path = concat_file.name
            
            target_width, target_height = self.RESOLUTION_MAP.get(
                target_resolution,
                (1280, 720)
            )
            
            # Build FFmpeg command
            cmd = [
                'ffmpeg',
                '-y',
                '-f', 'concat',
                '-safe', '0',
                '-i', concat_file_path,
                '-vf',
                f'scale={target_width}:{target_height}:force_original_aspect_ratio=decrease,'
                f'pad={target_width}:{target_height}:(ow-iw)/2:(oh-ih)/2:black',
                '-c:v', 'libx264',
                '-preset', 'fast',
                '-crf', '23',
                '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart',
                '-c:a', 'aac',
                '-b:a', '128k',
                output_path
            ]
            
            self.logger.debug(f"FFmpeg command: {' '.join(cmd)}")
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300
            )
            
            # Cleanup concat file
            try:
                os.unlink(concat_file_path)
            except:
                pass
            
            if result.returncode != 0:
                self.logger.error(f"FFmpeg error: {result.stderr}")
                raise FFmpegError(f"Stitching failed: {result.stderr}")
            
            self.logger.info(f"Stitching successful: {output_path}")
            return output_path
            
        except Exception as e:
            self.logger.error(f"Video stitching failed: {e}")
            raise VideoProcessingError(f"Stitching failed: {e}")
    
    async def stitch_videos_async(
        self,
        video_paths: List[str],
        output_path: str,
        target_resolution: str = "720p"
    ) -> str:
        """Async wrapper for video stitching"""
        return await asyncio.to_thread(
            self.stitch_videos,
            video_paths,
            output_path,
            target_resolution
        )