"""
Custom Exceptions for Video Generation Pipeline
"""


class PipelineError(Exception):
    """Base exception for pipeline errors"""
    pass


class EnvironmentError(PipelineError):
    """Environment configuration errors"""
    pass


class APIError(PipelineError):
    """API communication errors"""
    pass


class FALAPIError(APIError):
    """FAL API specific errors"""
    pass


class OpenRouterError(APIError):
    """OpenRouter API specific errors"""
    pass


class VideoProcessingError(PipelineError):
    """Video processing errors"""
    pass


class FFmpegError(VideoProcessingError):
    """FFmpeg operation errors"""
    pass


class ImageProcessingError(PipelineError):
    """Image processing errors"""
    pass


class WorkflowError(PipelineError):
    """Workflow execution errors"""
    pass


class ScriptGenerationError(PipelineError):
    """AI script generation errors"""
    pass