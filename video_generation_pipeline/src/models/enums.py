"""
Enumeration Definitions for Video Generation Pipeline
"""
from enum import Enum


class VideoModelWorkflow(str, Enum):
    """Available video generation workflows"""
    GROK_IMAGE_TO_VIDEO = "grok_image_to_video"
    VEO_31_FRAME_TO_VIDEO = "veo_31_frame_to_video"
    OMNHUMAN_PORTRAIT = "omnihuman_portrait"
    KLING3_MULTI_PROMPT = "kling3_multi_prompt"
    
    @classmethod
    def get_display_names(cls) -> dict:
        """Get user-friendly display names"""
        return {
            cls.GROK_IMAGE_TO_VIDEO: "🎬 Grok Image-to-Video (Single Frame Animation)",
            cls.VEO_31_FRAME_TO_VIDEO: "🎥 VEO 3.1 Frame-to-Video (First/Last Frame Flow)",
            cls.OMNHUMAN_PORTRAIT: "👤 OmniHuman Portrait (Realistic Human Animation)",
            cls.KLING3_MULTI_PROMPT: "🎞️ Kling 3 Multi-Prompt (15s Continuous Scenes)"
        }
    
    @property
    def display_name(self) -> str:
        return self.get_display_names()[self]


class AspectRatio(str, Enum):
    """Supported aspect ratios"""
    AUTO = "auto"
    RATIO_16_9 = "16:9"
    RATIO_4_3 = "4:3"
    RATIO_3_2 = "3:2"
    RATIO_1_1 = "1:1"
    RATIO_2_3 = "2:3"
    RATIO_3_4 = "3:4"
    RATIO_9_16 = "9:16"


class Resolution(str, Enum):
    """Supported video resolutions"""
    RES_480P = "480p"
    RES_720P = "720p"
    RES_1080P = "1080p"
    RES_4K = "4k"


class ImageSize(str, Enum):
    """Supported image sizes for editing"""
    SQUARE_HD = "square_hd"
    PORTRAIT_4_3 = "portrait_4_3"
    PORTRAIT_16_9 = "portrait_16_9"
    LANDSCAPE_4_3 = "landscape_4_3"
    LANDSCAPE_16_9 = "landscape_16_9"
    AUTO_2K = "auto_2K"


class VeoDuration(str, Enum):
    """VEO 3.1 specific durations"""
    DURATION_4S = "4s"
    DURATION_6S = "6s"
    DURATION_7S = "7s"
    DURATION_8S = "8s"