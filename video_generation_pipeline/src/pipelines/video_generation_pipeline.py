"""
Multi-Model Video Generation Pipeline
Supports Grok, VEO 3.1, OmniHuman, and Kling 3
"""
import os
from typing import Optional, Callable, List
from datetime import datetime
from pathlib import Path

from src.pipelines.base_pipeline import BasePipeline
from src.api.fal_client_wrapper import FALClientWrapper
from src.processing.video_processor import VideoProcessor
from src.models.data_models import (
    VideoGenerationRequest,
    VideoGenerationResult,
    VideoSegment
)
from src.models.enums import VideoModelWorkflow

# Import config
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import config


class VideoGenerationPipeline(BasePipeline):
    """Production-grade multi-model video generation pipeline"""
    
    def __init__(self):
        super().__init__("video_generation")
        self.fal_client = FALClientWrapper()
        self.video_processor = VideoProcessor()
        
        # Model endpoints
        self.endpoints = {
            VideoModelWorkflow.GROK_IMAGE_TO_VIDEO: config.VIDEO_MODEL_GROK,
            VideoModelWorkflow.VEO_31_FRAME_TO_VIDEO: config.VIDEO_MODEL_VEO_31_FLF,
            VideoModelWorkflow.OMNHUMAN_PORTRAIT: config.VIDEO_MODEL_OMNIHUMAN,
            VideoModelWorkflow.KLING3_MULTI_PROMPT: config.VIDEO_MODEL_KLING3
        }
        
        self.logger.info("Video generation pipeline initialized")
    
    async def generate_single_segment(
        self,
        request: VideoGenerationRequest,
        segment_index: int = 0,
        previous_video_url: Optional[str] = None,
        progress_callback: Optional[Callable] = None
    ) -> VideoGenerationResult:
        """Generate a single video segment"""
        
        # Determine endpoint
        if request.workflow == VideoModelWorkflow.VEO_31_FRAME_TO_VIDEO and previous_video_url:
            endpoint = config.VIDEO_MODEL_VEO_31_EXTEND
            request.video_url = previous_video_url
        else:
            endpoint = self.endpoints[request.workflow]
        
        self.logger.info(f"Generating segment {segment_index} with {request.workflow.value}")
        
        try:
            # Submit job
            job_result = await self.fal_client.generate_video(
                endpoint,
                request.to_fal_params(),
                lambda e: progress_callback(e, segment_index) if progress_callback else None
            )
            
            # Parse result
            result = VideoGenerationResult.from_fal_response(
                job_result["result"],
                request.workflow,
                job_result["request_id"]
            )
            
            self.logger.info(
                f"Segment {segment_index} complete: "
                f"{result.width}x{result.height}, {result.duration}s"
            )
            
            return result
            
        except Exception as e:
            self.logger.error(f"Segment {segment_index} generation failed: {e}")
            raise
    
    async def generate_veo_extended(
        self,
        request: VideoGenerationRequest,
        progress_callback: Optional[Callable] = None
    ) -> VideoGenerationResult:
        """Generate extended VEO 3.1 video with multiple segments.
        
        VEO 3.1 extend API produces a continuous extended video each time,
        so we do NOT need ffmpeg to concatenate segments. The last extension
        result already contains the full extended video.
        """
        
        segments: List[VideoSegment] = []
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        num_segments = request.num_segments
        
        self.logger.info(f"Starting VEO extended generation: {num_segments} segments")
        
        try:
            # Generate first segment (8s)
            if progress_callback:
                progress_callback({"status": "starting", "segment": 0, "total": num_segments}, 0)
            
            first_request = VideoGenerationRequest(
                workflow=VideoModelWorkflow.VEO_31_FRAME_TO_VIDEO,
                prompt=request.prompt,
                first_frame_url=request.first_frame_url,
                last_frame_url=request.last_frame_url or request.first_frame_url,
                duration="8s",
                aspect_ratio=request.aspect_ratio,
                resolution=request.resolution,
                generate_audio=request.generate_audio
            )
            
            result1 = await self.generate_single_segment(first_request, 0, None, progress_callback)
            
            # Save first segment info
            seg1_path = str(config.VIDEO_SEGMENTS_DIR / f"veo_seg0_{timestamp}.mp4")
            await self.video_processor.download_video_async(result1.video_url, seg1_path)
            
            segments.append(VideoSegment(
                segment_index=0,
                video_url=result1.video_url,
                local_path=seg1_path,
                duration=8.0,
                request_id=result1.request_id
            ))
            
            last_video_url = result1.video_url
            last_result = result1
            
            # Generate extension segments (7s each)
            # VEO extend API takes the previous video and returns a NEW extended video
            # containing the original + extension, so each result is cumulative.
            for i in range(1, num_segments):
                if progress_callback:
                    progress_callback({"status": "extending", "segment": i, "total": num_segments}, i)
                
                self.logger.info(f"Generating extension {i}/{num_segments-1}")
                
                extend_request = VideoGenerationRequest(
                    workflow=VideoModelWorkflow.VEO_31_FRAME_TO_VIDEO,
                    prompt=f"{request.prompt} Continue naturally.",
                    video_url=last_video_url,
                    duration="7s",
                    aspect_ratio=request.aspect_ratio,
                    resolution=request.resolution,
                    generate_audio=request.generate_audio
                )
                
                result = await self.generate_single_segment(
                    extend_request, i, last_video_url, progress_callback
                )
                
                # Save segment info for tracking
                seg_path = str(config.VIDEO_SEGMENTS_DIR / f"veo_seg{i}_{timestamp}.mp4")
                await self.video_processor.download_video_async(result.video_url, seg_path)
                
                segments.append(VideoSegment(
                    segment_index=i,
                    video_url=result.video_url,
                    local_path=seg_path,
                    duration=7.0,
                    request_id=result.request_id
                ))
                
                last_video_url = result.video_url
                last_result = result
            
            # VEO extend API already produces the full extended video in the last result.
            # No ffmpeg stitching needed - just use the last segment's video directly.
            if progress_callback:
                progress_callback({"status": "finalizing", "segments": len(segments)}, num_segments)
            
            final_path = str(config.OUTPUT_DIR / f"veo_final_{timestamp}.mp4")
            
            # The last extension result contains the complete extended video
            # Download it as the final output
            last_seg_path = segments[-1].local_path
            self.logger.info(
                f"Using last extension result as final video (no ffmpeg concat needed)"
            )
            
            # Copy the last segment (which is the full extended video) to final output
            import shutil
            shutil.copy2(last_seg_path, final_path)
            
            total_duration = 8.0 + (len(segments) - 1) * 7.0
            
            final_result = VideoGenerationResult(
                workflow=VideoModelWorkflow.VEO_31_FRAME_TO_VIDEO,
                video_url=last_result.video_url,
                width=last_result.width,
                height=last_result.height,
                duration=total_duration,
                fps=last_result.fps,
                num_frames=int(total_duration * last_result.fps),
                file_name=f"veo_final_{timestamp}.mp4",
                content_type="video/mp4",
                request_id=segments[0].request_id,
                segments=segments,
                has_audio=True,
                local_path=final_path
            )
            
            self.log_operation(
                operation="veo_extended_generation",
                inputs={"num_segments": num_segments, "prompt": request.prompt},
                outputs={"duration": total_duration, "file": final_path},
            )
            
            self.logger.info(f"VEO extended video complete: {total_duration:.1f}s")
            return final_result
            
        except Exception as e:
            self.logger.error(f"VEO extended generation failed: {e}")
            raise
    
    async def generate_kling3_multi_prompt(
        self,
        request: VideoGenerationRequest,
        progress_callback: Optional[Callable] = None
    ) -> VideoGenerationResult:
        """Generate Kling 3 video using multi-prompt mode.
        
        Kling 3 multi-prompt sends all 3 scene prompts (5s each) in a single API call,
        producing a continuous 15s video. No segment stitching needed.
        """
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        endpoint = self.endpoints[VideoModelWorkflow.KLING3_MULTI_PROMPT]
        
        # Calculate total duration from multi_prompts
        total_duration = 0.0
        if request.multi_prompts:
            total_duration = sum(float(mp.duration) for mp in request.multi_prompts)
        
        num_scenes = len(request.multi_prompts) if request.multi_prompts else 0
        
        self.logger.info(
            f"Starting Kling 3 multi-prompt generation: "
            f"{num_scenes} scenes, {total_duration}s total"
        )
        
        try:
            if progress_callback:
                progress_callback({
                    "status": "submitting",
                    "model": "kling3",
                    "scenes": num_scenes,
                    "total_duration": total_duration
                }, 0)
            
            # Submit the multi-prompt job (single API call)
            job_result = await self.fal_client.generate_video(
                endpoint,
                request.to_fal_params(),
                lambda e: progress_callback(e, 0) if progress_callback else None
            )
            
            # Parse result
            result = VideoGenerationResult.from_fal_response(
                job_result["result"],
                VideoModelWorkflow.KLING3_MULTI_PROMPT,
                job_result["request_id"]
            )
            
            # Download the video
            local_path = str(config.OUTPUT_DIR / f"kling3_multi_{timestamp}.mp4")
            await self.video_processor.download_video_async(result.video_url, local_path)
            result.local_path = local_path
            
            # Override duration if API doesn't return it
            if result.duration == 0:
                result.duration = total_duration
            
            if progress_callback:
                progress_callback({
                    "status": "complete",
                    "model": "kling3",
                    "duration": result.duration
                }, 1)
            
            self.log_operation(
                operation="kling3_multi_prompt_generation",
                inputs={
                    "num_scenes": num_scenes,
                    "total_duration": total_duration,
                    "image_url": request.first_frame_url
                },
                outputs={
                    "video_url": result.video_url,
                    "actual_duration": result.duration,
                    "file": local_path
                }
            )
            
            self.logger.info(
                f"Kling 3 multi-prompt video complete: "
                f"{result.duration}s, {result.width}x{result.height}"
            )
            
            return result
            
        except Exception as e:
            self.logger.error(f"Kling 3 multi-prompt generation failed: {e}")
            raise
    
    async def process(
        self,
        request: VideoGenerationRequest,
        progress_callback: Optional[Callable] = None
    ) -> VideoGenerationResult:
        """Main entry point for video generation"""
        
        start_time = datetime.now()
        
        try:
            if request.workflow == VideoModelWorkflow.VEO_31_FRAME_TO_VIDEO and request.auto_extend:
                result = await self.generate_veo_extended(request, progress_callback)
            elif request.workflow == VideoModelWorkflow.KLING3_MULTI_PROMPT:
                result = await self.generate_kling3_multi_prompt(request, progress_callback)
            else:
                result = await self.generate_single_segment(
                    request, 0, None, progress_callback
                )
                
                # Download single video
                if request.workflow == VideoModelWorkflow.VEO_31_FRAME_TO_VIDEO:
                    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                    local_path = str(config.OUTPUT_DIR / f"veo_single_{timestamp}.mp4")
                    result.local_path = await self.video_processor.download_video_async(
                        result.video_url,
                        local_path
                    )
            
            # Calculate processing time
            duration = (datetime.now() - start_time).total_seconds()
            result.processing_time = duration
            
            self.log_operation(
                operation="video_generation",
                inputs={
                    "workflow": request.workflow.value,
                    "duration_setting": request.duration
                },
                outputs={
                    "video_url": result.video_url,
                    "actual_duration": result.duration,
                    "has_audio": result.has_audio
                },
                duration_ms=duration * 1000
            )
            
            return result
            
        except Exception as e:
            self.logger.error(f"Video generation failed: {e}")
            raise