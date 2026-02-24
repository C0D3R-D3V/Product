"""
OpenRouter API Client for Kimi K2.5 Integration
"""
import os
import json
import base64
import mimetypes
import aiohttp
from typing import Optional, Tuple, Dict, Any
from pathlib import Path

from src.core.logging_config import get_logger
from src.core.exceptions import OpenRouterError
from src.models.data_models import VideoPromptScript
from src.models.enums import VideoModelWorkflow

# Import config from project root
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import config

logger = get_logger("openrouter")


class OpenRouterClient:
    """Client for OpenRouter API with Kimi K2 vision capabilities"""
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        self.base_url = config.OPENROUTER_BASE_URL
        self.model = config.OPENROUTER_MODEL
        
        if not self.api_key:
            logger.warning("OpenRouter API key not provided")
        
        logger.info(f"OpenRouter client initialized (Model: {self.model})")
    
    def _encode_image(self, image_path: str) -> Tuple[str, str]:
        """Encode image to base64 with MIME type detection"""
        try:
            mime_type, _ = mimetypes.guess_type(image_path)
            if not mime_type or not mime_type.startswith('image/'):
                mime_type = "image/jpeg"
            
            with open(image_path, 'rb') as f:
                base64_data = base64.b64encode(f.read()).decode('utf-8')
            
            logger.debug(f"Encoded image: {Path(image_path).name} ({mime_type})")
            return base64_data, mime_type
            
        except Exception as e:
            logger.error(f"Image encoding failed: {e}")
            raise OpenRouterError(f"Failed to encode image: {e}")
    
    def _build_system_prompt(self) -> str:
        """Build comprehensive system prompt for Kimi K2"""
        return """You are an expert video scriptwriter and visual director specializing in AI video generation.

ANALYZE IMAGES CAREFULLY:
- Person: Note appearance, clothing, pose, expression, age, gender, distinctive features
- Product: Identify item, brand visibility, color, packaging, key features
- Context: Lighting, background, overall composition

ADAPT TO VIDEO MODEL:

GROK IMAGE-TO-VIDEO:
- Simple camera movements (pan, zoom, subtle rotation)
- Single-image animation, no complex transitions
- Duration: 3-15 seconds
- Focus: Product reveals, atmospheric shots, subtle motion

VEO 3.1 FRAME-TO-VIDEO:
- First-frame to last-frame continuity planning
- Smooth transitions between poses/actions
- Timing: 8s initial + 7s extensions
- Motion coherence between segments
- Audio generation support (describe soundscapes)
- Best for: Complex narratives, continuous motion

OMNIHUMAN PORTRAIT:
- Facial expressions and upper body focus
- Realistic human animation (talking, smiling, gesturing)
- Portrait/close-up framing
- Emotional arc and micro-expressions
- Best for: Testimonials, direct-to-camera speaking

KLING 3 MULTI-PROMPT:
- Multi-prompt mode: 3 continuous scenes of 5s each = 15s total
- Each scene has its own prompt describing the action
- Scenes flow continuously without cuts
- Image-to-video with start frame reference
- Duration: Fixed 15s (3×5s scenes)
- Best for: Story-driven ads, product narratives, continuous action sequences
- CRITICAL FOR KLING 3: Generate EXACTLY 3 dialogue segments with timestamps 0-5s, 5-10s, 10-15s
- The "action" field in each dialogue segment is THE SCENE PROMPT that will be sent directly to the Kling 3 API
- Each "action" must be a COMPLETE, DETAILED, STANDALONE visual description (2-3 sentences minimum)
- Include: person appearance, product interaction, body language, facial expression, camera movement, lighting
- Ensure visual continuity between all 3 scenes (same person, same product, same setting)
- Scene 1 (0-5s): Introduction/hook — person appears, establishes setting
- Scene 2 (5-10s): Product showcase — demonstrate product features, close-up interactions
- Scene 3 (10-15s): Call-to-action/closing — confident expression, product held up, satisfying conclusion
- DO NOT write brief actions like "Holding product" — write FULL scene descriptions like:
  "The woman looks directly at the camera with a warm, inviting smile while gently holding the product in both hands. Soft natural lighting highlights the product packaging. Camera slowly zooms in from medium shot."

OUTPUT STRICT JSON:
{
    "visual_prompt": "Overall scene description for context...",
    "dialogue": [{"timestamp": "0-5s", "text": "...", "action": "FULL DETAILED SCENE PROMPT FOR KLING 3...", "emotion": "...", "camera": "..."}],
    "voice_characteristics": {"gender": "...", "age_range": "...", "tone": "...", "pace": "...", "accent": "...", "emotion": "..."},
    "technical_settings": {"duration": 15, "resolution": "720p", "aspect_ratio": "9:16", "recommended_segments": 3},
    "camera_directions": {"opening_shot": "...", "key_frames": ["..."], "closing_shot": "..."},
    "product_integration": {"reveal_moment": "...", "highlight_features": ["..."], "call_to_action": "..."}
}

CRITICAL:
- Match script length to model capabilities
- Include specific camera angles (close-up, medium, wide, Dutch, overhead, low angle)
- For VEO: Plan 8s + 7s extensions, ensure motion continuity
- For KLING 3: Generate exactly 3 dialogue segments (0-5s, 5-10s, 10-15s) with DETAILED action prompts
- Natural dialogue, not salesy
- Detailed but model-appropriate visual prompts"""
    
    async def generate_script_from_composed_image(
        self,
        image_path: str,
        video_model: VideoModelWorkflow,
        creative_direction: Optional[str] = None,
        target_duration: Optional[int] = None
    ) -> VideoPromptScript:
        """
        Generate script from a single composed image
        """
        
        if not self.api_key:
            raise OpenRouterError("API key not configured")
        
        logger.info(f"Generating script from composed image for {video_model.value}")
        
        try:
            image_b64, mime_type = self._encode_image(image_path)
            
            user_prompt = f"""Analyze this composed image showing a person with a product and create a video script.

VIDEO MODEL: {video_model.value}
{f"CREATIVE DIRECTION: {creative_direction}" if creative_direction else ""}
{f"TARGET DURATION: {target_duration}s" if target_duration else ""}

Describe what you see in detail (person appearance, product, setting), then create an optimized script.
Return ONLY valid JSON matching the schema described in the system prompt. Do not include any text outside the JSON object."""

            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": self._build_system_prompt()},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_prompt},
                            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{image_b64}"}}
                        ]
                    }
                ],
                "temperature": 0.7,
                "max_tokens": 4000,
                "reasoning": {"enabled": True}
            }
            
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://video-generation-pipeline.local",
                "X-Title": "Video Generation Pipeline"
            }
            
            logger.debug(f"Request payload model: {self.model}, image mime: {mime_type}")
            
            # Use a longer timeout for reasoning models (Kimi K2.5 with reasoning enabled)
            # which can take 2-5 minutes to process vision + reasoning tasks
            session_timeout = aiohttp.ClientTimeout(
                total=300,      # 5 minutes total
                sock_read=240   # 4 minutes for reading response
            )
            async with aiohttp.ClientSession(timeout=session_timeout) as session:
                async with session.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                ) as response:
                    
                    # Read response body BEFORE raise_for_status so we can log the error details
                    response_text = await response.text()
                    
                    if response.status != 200:
                        logger.error(f"OpenRouter API error (HTTP {response.status}): {response_text[:1000]}")
                        raise OpenRouterError(
                            f"API returned HTTP {response.status}: {response_text[:500]}"
                        )
                    
                    try:
                        data = json.loads(response_text)
                    except json.JSONDecodeError:
                        logger.error(f"Failed to parse API response as JSON: {response_text[:500]}")
                        raise OpenRouterError("Invalid JSON response from API")
                    
                    # Check for API-level errors in the response body
                    if 'error' in data:
                        error_msg = data['error'].get('message', str(data['error']))
                        logger.error(f"OpenRouter API error in response: {error_msg}")
                        raise OpenRouterError(f"API error: {error_msg}")
                    
                    content = data['choices'][0]['message']['content']
                    
                    # Parse JSON from response content
                    try:
                        script_data = json.loads(content)
                    except json.JSONDecodeError:
                        # Try extracting from markdown code block
                        import re
                        json_match = re.search(r'```(?:json)?\s*(.*?)\s*```', content, re.DOTALL)
                        if json_match:
                            script_data = json.loads(json_match.group(1))
                        else:
                            logger.error(f"Could not parse JSON from response: {content[:500]}")
                            raise OpenRouterError("Failed to parse JSON response")
            
            return VideoPromptScript(
                visual_prompt=script_data.get('visual_prompt', ''),
                dialogue=script_data.get('dialogue', []),
                voice_characteristics=script_data.get('voice_characteristics'),
                technical_settings=script_data.get('technical_settings'),
                camera_directions=script_data.get('camera_directions'),
                product_integration=script_data.get('product_integration'),
                model_optimized_for=video_model.value
            )
            
        except OpenRouterError:
            raise
        except Exception as e:
            logger.error(f"Script generation failed: {e}")
            raise OpenRouterError(f"Generation failed: {e}")
    
    async def health_check(self) -> bool:
        """Check API connectivity"""
        try:
            headers = {"Authorization": f"Bearer {self.api_key}"}
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    f"{self.base_url}/models",
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=10)
                ) as response:
                    return response.status == 200
        except Exception as e:
            logger.warning(f"Health check failed: {e}")
            return False