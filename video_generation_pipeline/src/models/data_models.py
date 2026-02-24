"""
Data Models and Dataclasses
"""
from dataclasses import dataclass, asdict, field
from typing import Dict, Any, Optional, List, Union
from datetime import datetime

from src.models.enums import *


@dataclass
class DialogueSegment:
    """Represents a single dialogue segment with timing"""
    timestamp: str
    text: str
    action: str
    emotion: Optional[str] = None
    camera: Optional[str] = None
    
    @property
    def start_time(self) -> float:
        """Extract start time in seconds"""
        return float(self.timestamp.split('-')[0].replace('s', ''))
    
    @property
    def end_time(self) -> float:
        """Extract end time in seconds"""
        return float(self.timestamp.split('-')[1].replace('s', ''))


@dataclass
class VideoPromptScript:
    """Complete video generation script with all metadata"""
    visual_prompt: str
    dialogue: List[Dict[str, Any]] = field(default_factory=list)
    voice_characteristics: Optional[Dict[str, str]] = None
    technical_settings: Optional[Dict[str, Any]] = None
    camera_directions: Optional[Dict[str, Any]] = None
    product_integration: Optional[Dict[str, Any]] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    model_optimized_for: Optional[str] = None
    
    @classmethod
    def from_json_file(cls, filepath: str) -> 'VideoPromptScript':
        """Load script from JSON file"""
        import json
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls(**data)
    
    def to_json_file(self, filepath: str):
        """Save script to JSON file"""
        import json
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)
    
    def get_dialogue_segments(self) -> List[DialogueSegment]:
        """Parse dialogue into structured segments"""
        return [DialogueSegment(**d) for d in self.dialogue]


@dataclass
class Kling3MultiPromptElement:
    """A single prompt element for Kling 3 multi-prompt video generation"""
    duration: str = "5"
    prompt: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for FAL API"""
        return {
            "duration": self.duration,
            "prompt": self.prompt
        }


@dataclass
class ImageEditRequest:
    """Request parameters for image editing"""
    prompt: str
    image_urls: List[str]
    image_size: ImageSize = ImageSize.AUTO_2K
    num_images: int = 1
    enable_safety_checker: bool = True
    seed: Optional[int] = None
    
    def to_fal_params(self) -> Dict[str, Any]:
        """Convert to FAL API parameters"""
        params = {
            "prompt": self.prompt,
            "image_urls": self.image_urls,
            "image_size": self.image_size.value,
            "num_images": self.num_images,
            "max_images": self.num_images,
            "enable_safety_checker": self.enable_safety_checker
        }
        if self.seed is not None:
            params["seed"] = self.seed
        return params


@dataclass
class ImageEditResult:
    """Result from image editing"""
    image_url: str
    local_path: Optional[str] = None
    request_id: Optional[str] = None
    processing_time: Optional[float] = None
    
    @classmethod
    def from_fal_response(cls, response: Dict[str, Any], request_id: Optional[str] = None) -> 'ImageEditResult':
        """Parse FAL API response"""
        images = response.get("images", [])
        if images:
            return cls(
                image_url=images[0].get("url"),
                request_id=request_id
            )
        raise ValueError("No images in response")


@dataclass
class VideoGenerationRequest:
    """Base request parameters for video generation"""
    workflow: VideoModelWorkflow
    prompt: str
    duration: Union[int, str] = 6
    aspect_ratio: AspectRatio = AspectRatio.RATIO_9_16
    resolution: Resolution = Resolution.RES_720P
    generate_audio: bool = True
    
    # VEO 3.1 specific
    first_frame_url: Optional[str] = None
    last_frame_url: Optional[str] = None
    video_url: Optional[str] = None
    auto_extend: bool = True
    num_segments: int = 3
    
    # OmniHuman specific
    reference_image_url: Optional[str] = None
    
    # Kling 3 specific
    multi_prompts: Optional[List['Kling3MultiPromptElement']] = None
    kling3_generate_audio: bool = False
    end_image_url: Optional[str] = None
    
    # Grok API uses its own AspectRatioEnum with these valid values
    GROK_VALID_ASPECT_RATIOS = {"auto", "16:9", "9:16", "1:1", "4:3", "3:4"}
    
    def _get_grok_aspect_ratio(self) -> str:
        """Get aspect ratio value compatible with Grok's AspectRatioEnum.
        Grok supports: auto, 16:9, 9:16, 1:1, 4:3, 3:4. Default: auto."""
        ratio = self.aspect_ratio.value
        if ratio in self.GROK_VALID_ASPECT_RATIOS:
            return ratio
        # Map unsupported ratios to closest Grok equivalent
        ratio_map = {
            "3:2": "16:9",
            "2:3": "9:16",
        }
        return ratio_map.get(ratio, "auto")
    
    def to_fal_params(self) -> Dict[str, Any]:
        """Convert to FAL API parameters based on workflow"""
        
        if self.workflow == VideoModelWorkflow.GROK_IMAGE_TO_VIDEO:
            return {
                "prompt": self.prompt,
                "image_url": self.first_frame_url,
                "duration": self.duration if isinstance(self.duration, int) else 6,
                "aspect_ratio": self._get_grok_aspect_ratio(),
            }
        
        elif self.workflow == VideoModelWorkflow.VEO_31_FRAME_TO_VIDEO:
            if self.video_url:
                # Extension mode
                return {
                    "prompt": self.prompt,
                    "video_url": self.video_url,
                    "aspect_ratio": self.aspect_ratio.value,
                    "duration": "7s",
                    "resolution": self.resolution.value,
                    "generate_audio": self.generate_audio
                }
            else:
                # First-last-frame mode
                return {
                    "prompt": self.prompt,
                    "first_frame_url": self.first_frame_url,
                    "last_frame_url": self.last_frame_url,
                    "aspect_ratio": self.aspect_ratio.value,
                    "duration": self.duration if isinstance(self.duration, str) else "8s",
                    "resolution": self.resolution.value,
                    "generate_audio": self.generate_audio
                }
        
        elif self.workflow == VideoModelWorkflow.OMNHUMAN_PORTRAIT:
            return {
                "prompt": self.prompt,
                "image_url": self.reference_image_url or self.first_frame_url,
                "duration": self.duration if isinstance(self.duration, int) else 6,
                "aspect_ratio": self.aspect_ratio.value,
                "resolution": self.resolution.value
            }
        
        elif self.workflow == VideoModelWorkflow.KLING3_MULTI_PROMPT:
            # Kling 3 multi-prompt mode: uses multi_prompt list instead of single prompt
            # Total duration = sum of individual prompt durations (default 3x5s = 15s)
            params: Dict[str, Any] = {
                "image_url": self.first_frame_url,
            }
            
            # Build multi_prompt list
            if self.multi_prompts:
                params["multi_prompt"] = [mp.to_dict() for mp in self.multi_prompts]
            
            # Optional: end image for last frame reference
            if self.end_image_url:
                params["end_image_url"] = self.end_image_url
            
            # Optional: generate native audio
            if self.kling3_generate_audio:
                params["generate_audio"] = True
            
            return params
        
        else:
            raise ValueError(f"Unknown workflow: {self.workflow}")


@dataclass
class VideoSegment:
    """Represents a single video segment"""
    segment_index: int
    video_url: str
    local_path: Optional[str] = None
    duration: float = 8.0
    request_id: str = ""


@dataclass
class VideoGenerationResult:
    """Structured result from video generation"""
    workflow: VideoModelWorkflow
    video_url: str
    width: int
    height: int
    duration: float
    fps: int
    num_frames: int
    file_name: str
    content_type: str
    request_id: Optional[str] = None
    segments: List[VideoSegment] = field(default_factory=list)
    has_audio: bool = False
    local_path: Optional[str] = None
    processing_time: Optional[float] = None
    
    @classmethod
    def from_fal_response(cls, response: Dict[str, Any], workflow: VideoModelWorkflow, 
                         request_id: Optional[str] = None) -> 'VideoGenerationResult':
        """Parse FAL API response"""
        video_data = response.get("video", {})
        return cls(
            workflow=workflow,
            video_url=video_data.get("url"),
            width=video_data.get("width", 1280),
            height=video_data.get("height", 720),
            duration=video_data.get("duration", 0),
            fps=video_data.get("fps", 30),
            num_frames=video_data.get("num_frames", 0),
            file_name=video_data.get("file_name", "output.mp4"),
            content_type=video_data.get("content_type", "video/mp4"),
            request_id=request_id,
            has_audio=response.get("has_audio", False) or video_data.get("has_audio", False)
        )