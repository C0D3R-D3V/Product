"""
Gradio Web Interface - Two-Stage Workflow
Stage 1: Image Editing | Stage 2: Video Generation
"""

import os
import shutil
import json
from pathlib import Path
from typing import Optional, List
from datetime import datetime
import gradio as gr

from src.pipelines.image_editing_pipeline import ImageEditingPipeline
from src.pipelines.video_generation_pipeline import VideoGenerationPipeline
from src.api.openrouter_client import OpenRouterClient
from src.models.data_models import (
    VideoGenerationRequest,
    ImageEditRequest,
    VideoPromptScript,
    Kling3MultiPromptElement
)
from src.models.enums import *
from src.core.logging_config import get_logger

# Import config
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import config

logger = get_logger("gradio_interface")


def get_gallery_images(directory: Path) -> List[str]:
    """Get list of images in gallery folder"""
    if not directory.exists():
        return []
    return [f.name for f in sorted(directory.glob("*.*")) 
            if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.webp']]


def get_edited_images(directory: Path) -> List[str]:
    """Get list of edited images"""
    if not directory.exists():
        return []
    # Sort by modification time, newest first
    files = [f for f in directory.glob("*.png") if f.suffix.lower() == '.png']
    files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return [f.name for f in files]


def save_upload_to_gallery(upload_path: str, gallery_dir: Path) -> str:
    """Save uploaded file to gallery and return new path"""
    if not upload_path:
        return None
    
    gallery_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{Path(upload_path).name}"
    dest_path = gallery_dir / filename
    shutil.copy2(upload_path, dest_path)
    logger.info(f"Saved upload to gallery: {dest_path}")
    return str(dest_path)


class GradioInterface:
    """Two-stage Gradio interface: Image Edit → Video Gen"""
    
    def __init__(
        self,
        image_pipeline: ImageEditingPipeline,
        video_pipeline: VideoGenerationPipeline,
        script_generator: Optional[OpenRouterClient] = None
    ):
        self.image_pipeline = image_pipeline
        self.video_pipeline = video_pipeline
        self.script_generator = script_generator
        self.logger = logger
        
        self.logger.info("Gradio interface initialized")
    
    def create_interface(self) -> gr.Blocks:
        """Create complete interface with two stages"""
        
        css = """
        .gradio-container { max-width: 1400px !important; }
        button.primary { 
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%) !important;
            border: none !important;
        }
        .stage2-image-box { border: 2px solid #667eea; border-radius: 8px; padding: 10px; }
        """
        
        with gr.Blocks(title="AI Video Production Pipeline", css=css) as demo:
            
            gr.Markdown("""
            # 🎬 AI Video Production Pipeline
            ### Stage 1: Compose Image → Stage 2: Generate Video
            """)
            
            # ==========================================
            # GLOBAL STATE (Shared across tabs)
            # ==========================================
            # These states hold the current composed image data
            global_image_url = gr.State(value=None)
            global_image_path = gr.State(value=None)
            
            with gr.Tabs() as tabs:
                
                # ==========================================
                # STAGE 1: IMAGE EDITING
                # ==========================================
                with gr.TabItem("🖼️ Stage 1: Image Composition", id="stage1"):
                    stage1_components = self._build_stage1_image_editing(
                        global_image_url, global_image_path
                    )
                
                # ==========================================
                # STAGE 2: VIDEO GENERATION
                # ==========================================
                with gr.TabItem("🎬 Stage 2: Video Generation", id="stage2"):
                    self._build_stage2_video_generation(
                        global_image_url, global_image_path, tabs
                    )
                
                # Documentation
                with gr.TabItem("📚 Help & Examples", id="help"):
                    self._build_help_tab()
        
        return demo
    
    def _build_stage1_image_editing(self, global_url_state, global_path_state):
        """Build Stage 1: Image composition interface"""
        
        with gr.Row():
            # LEFT COLUMN: Inputs
            with gr.Column(scale=1):
                gr.Markdown("### 👤 Select Avatar / Person")
                
                with gr.Tabs():
                    with gr.TabItem("📁 From Gallery"):
                        avatar_gallery = gr.Dropdown(
                            choices=get_gallery_images(config.AVATARS_DIR),
                            label="Choose Avatar",
                            interactive=True
                        )
                        avatar_gallery_preview = gr.Image(
                            label="Preview",
                            height=200,
                            interactive=False
                        )
                    
                    with gr.TabItem("📤 Upload New"):
                        avatar_upload = gr.File(
                            label="Upload Avatar Image",
                            file_types=["image"],
                            type="filepath"
                        )
                        avatar_upload_preview = gr.Image(
                            label="Preview (Will be saved to gallery)",
                            height=200,
                            interactive=False
                        )
                        save_avatar_gallery = gr.Checkbox(
                            label="Save to Gallery for future use",
                            value=True
                        )
                
                gr.Markdown("### 🎁 Select Product")
                
                with gr.Tabs():
                    with gr.TabItem("📁 From Gallery"):
                        product_gallery = gr.Dropdown(
                            choices=get_gallery_images(config.PRODUCTS_DIR),
                            label="Choose Product",
                            interactive=True
                        )
                        product_gallery_preview = gr.Image(
                            label="Preview",
                            height=200,
                            interactive=False
                        )
                    
                    with gr.TabItem("📤 Upload New"):
                        product_upload = gr.File(
                            label="Upload Product Image",
                            file_types=["image"],
                            type="filepath"
                        )
                        product_upload_preview = gr.Image(
                            label="Preview (Will be saved to gallery)",
                            height=200,
                            interactive=False
                        )
                        save_product_gallery = gr.Checkbox(
                            label="Save to Gallery for future use",
                            value=True
                        )
                
                gr.Markdown("### ✏️ Composition Settings")
                
                edit_prompt = gr.Textbox(
                    label="Image Editing Prompt",
                    value="A professional photo of the person naturally holding and showcasing the product with a warm, genuine smile. Maintain consistent lighting and professional photography style. The product should be clearly visible in their hands.",
                    lines=3
                )
                
                with gr.Accordion("⚙️ Advanced Settings", open=False):
                    image_size = gr.Dropdown(
                        choices=["square_hd", "portrait_4_3", "portrait_16_9", 
                                "landscape_4_3", "landscape_16_9", "auto_2K"],
                        value="auto_2K",
                        label="Output Image Size"
                    )
                    
                    seed = gr.Number(
                        label="Seed (Optional, for reproducibility)",
                        value=None,
                        precision=0
                    )
                    
                    enable_safety = gr.Radio(
                        choices=[("Enabled", True), ("Disabled", False)],
                        value=True,
                        label="Safety Checker"
                    )
                
                generate_image_btn = gr.Button(
                    "🎨 Generate Composed Image",
                    variant="primary",
                    size="lg"
                )
                
                gr.Markdown("""
                **💡 Tips:**
                - Use gallery images for consistency
                - Upload new images to expand your library
                - Edit prompt to control composition style
                - Higher resolution (auto_2K) for better video quality
                """)
            
            # RIGHT COLUMN: Output
            with gr.Column(scale=1):
                gr.Markdown("### 🖼️ Generated Output")
                
                composed_image_output = gr.Image(
                    label="Composed Image (Ready for Video Generation)",
                    height=400,
                    interactive=False
                )
                
                image_generation_info = gr.Markdown("*Click 'Generate' to create composed image*")
                
                # Button to proceed to Stage 2
                proceed_to_video_btn = gr.Button(
                    "➡️ Proceed to Video Generation",
                    variant="secondary",
                    size="lg",
                    visible=False
                )
        
        # ==========================================
        # EVENT HANDLERS FOR STAGE 1
        # ==========================================
        
        # Gallery preview handlers
        def show_gallery_preview(filename, is_avatar=True):
            if not filename:
                return None
            folder = config.AVATARS_DIR if is_avatar else config.PRODUCTS_DIR
            return str(folder / filename)
        
        avatar_gallery.change(
            fn=lambda x: show_gallery_preview(x, True),
            inputs=[avatar_gallery],
            outputs=[avatar_gallery_preview]
        )
        
        product_gallery.change(
            fn=lambda x: show_gallery_preview(x, False),
            inputs=[product_gallery],
            outputs=[product_gallery_preview]
        )
        
        # Upload preview handlers
        def show_upload_preview(file_obj):
            if file_obj is None:
                return None
            return file_obj
        
        avatar_upload.change(
            fn=show_upload_preview,
            inputs=[avatar_upload],
            outputs=[avatar_upload_preview]
        )
        
        product_upload.change(
            fn=show_upload_preview,
            inputs=[product_upload],
            outputs=[product_upload_preview]
        )
        
        # Generate image button - UPDATED to set global states
        def on_image_generated(result_image, info, image_url, image_path):
            """Handle image generation completion"""
            # Return values for all outputs including global states
            return {
                composed_image_output: result_image,
                image_generation_info: info,
                proceed_to_video_btn: gr.update(visible=True),
                global_url_state: image_url,
                global_path_state: image_path
            }
        
        generate_image_btn.click(
            fn=self._generate_composed_image,
            inputs=[
                avatar_gallery, avatar_upload, save_avatar_gallery,
                product_gallery, product_upload, save_product_gallery,
                edit_prompt, image_size, seed, enable_safety
            ],
            outputs=[
                composed_image_output,
                image_generation_info,
                global_url_state,  # This sets the global state
                global_path_state,  # This sets the global state
                proceed_to_video_btn
            ]
        )
        
        return {
            'global_url': global_url_state,
            'global_path': global_path_state,
            'proceed_btn': proceed_to_video_btn
        }
    
    def _build_stage2_video_generation(self, global_url_state, global_path_state, tabs_component):
        """Build Stage 2: Video generation interface"""
        
        with gr.Row():
            # LEFT COLUMN: Inputs
            with gr.Column(scale=1):
                
                # Show the composed image from Stage 1 - WITH REFRESH CAPABILITY
                gr.Markdown("### 🖼️ Source Image (From Stage 1)")
                
                with gr.Row():
                    # Option to select from recently edited images
                    with gr.Column(scale=2):
                        edited_image_selector = gr.Dropdown(
                            choices=get_edited_images(config.EDITED_IMAGES_DIR),
                            label="Or select from recent edited images",
                            value=None,
                            interactive=True
                        )
                    
                    with gr.Column(scale=1):
                        refresh_edited_btn = gr.Button("🔄 Refresh", size="sm")
                
                source_image_display = gr.Image(
                    label="Composed Image",
                    height=250,
                    interactive=False,
                    elem_classes=["stage2-image-box"]
                )
                
                # Button to load selected edited image
                load_edited_btn = gr.Button("📂 Load Selected Image", size="sm")
                
                # Hidden states that will be updated when image is loaded
                stage2_image_url = gr.State(value=None)
                stage2_image_path = gr.State(value=None)
                
                gr.Markdown("### 🎬 Video Generation Workflow")
                
                workflow_select = gr.Radio(
                    choices=[(v.display_name, v.value) for v in VideoModelWorkflow],
                    value=VideoModelWorkflow.VEO_31_FRAME_TO_VIDEO.value,
                    label="Select Video Model"
                )
                
                # Workflow info boxes
                with gr.Group(visible=False) as grok_info_box:
                    gr.Markdown("""
                    **🎬 Grok Image-to-Video**
                    - Simple image animation
                    - Duration: 3-15 seconds
                    - Best for: Subtle movements, atmospheric shots
                    - No audio generation
                    """)
                
                with gr.Group(visible=True) as veo_info_box:
                    gr.Markdown("""
                    **🎥 VEO 3.1 Frame-to-Video**
                    - First/Last frame continuity
                    - Multi-segment extension (8s + 7s×n)
                    - High-quality coherent motion
                    - Audio generation supported
                    - Best for: Complex narratives, continuous action
                    """)
                
                with gr.Group(visible=False) as omni_info_box:
                    gr.Markdown("""
                    **👤 OmniHuman Portrait**
                    - Realistic human portrait animation
                    - Facial expressions and talking
                    - Best for: Testimonials, speaking to camera
                    - Portrait framing optimized
                    """)
                
                with gr.Group(visible=False) as kling3_info_box:
                    gr.Markdown("""
                    **🎞️ Kling 3 Multi-Prompt**
                    - 3 continuous scenes × 5s each = 15s total
                    - Multi-prompt: different action per scene
                    - Image-to-video with start frame
                    - Smooth scene transitions
                    - Optional native audio generation
                    - Best for: Story-driven ads, product narratives
                    """)
                
                # Last frame upload (for VEO)
                with gr.Group(visible=True) as last_frame_group:
                    gr.Markdown("### 🎞️ Last Frame (Optional for VEO)")
                    last_frame_upload = gr.File(
                        label="Upload Last Frame (for frame-to-frame flow)",
                        file_types=["image"],
                        type="filepath"
                    )
                    gr.Markdown("*Leave empty to use first frame as last frame*")
                
                gr.Markdown("### 🤖 AI Script Generation")
                
                creative_direction = gr.Textbox(
                    label="Creative Direction / Hook (Optional)",
                    placeholder="e.g., 'Energetic product unboxing', 'Calm skincare routine tutorial', 'Professional tech review'",
                    lines=2
                )
                
                target_duration = gr.Slider(
                    minimum=0,
                    maximum=30,
                    value=0,
                    step=1,
                    label="Target Duration (seconds)",
                    info="0 = Auto (AI decides optimal length)"
                )
                
                generate_script_btn = gr.Button(
                    "📝 Generate AI Script",
                    variant="primary"
                )
                
                # Script editor (populated by AI or manual)
                gr.Markdown("### ✏️ Video Script (Editable)")
                
                script_json_editor = gr.Code(
                    label="Script JSON (You can edit this)",
                    language="json",
                    lines=15
                )
                
                # Model-specific settings
                with gr.Group(visible=False) as grok_settings_box:
                    gr.Markdown("**Grok Settings**")
                    grok_duration = gr.Slider(3, 15, 6, 1, label="Duration (seconds)")
                    grok_resolution = gr.Radio(["480p", "720p"], value="720p", label="Resolution")
                    grok_aspect = gr.Dropdown(["9:16", "16:9", "1:1"], value="9:16", label="Aspect Ratio")
                
                with gr.Group(visible=True) as veo_settings_box:
                    gr.Markdown("**VEO 3.1 Settings**")
                    veo_duration = gr.Dropdown(["4s", "6s", "8s"], value="8s", label="Initial Segment")
                    veo_segments = gr.Slider(1, 5, 3, 1, label="Number of Segments")
                    veo_resolution = gr.Dropdown(["720p", "1080p", "4k"], value="720p", label="Resolution")
                    veo_aspect = gr.Dropdown(["9:16", "16:9"], value="9:16", label="Aspect Ratio")
                    veo_audio = gr.Checkbox(label="Generate Audio", value=True)
                
                with gr.Group(visible=False) as omni_settings_box:
                    gr.Markdown("**OmniHuman Settings**")
                    omni_duration = gr.Slider(3, 15, 6, 1, label="Duration (seconds)")
                    omni_resolution = gr.Radio(["480p", "720p", "1080p"], value="720p", label="Resolution")
                    omni_aspect = gr.Dropdown(["9:16", "16:9", "1:1"], value="9:16", label="Aspect Ratio")
                
                with gr.Group(visible=False) as kling3_settings_box:
                    gr.Markdown("**Kling 3 Multi-Prompt Settings**")
                    gr.Markdown("*3 scenes × 5s each = 15s continuous video*")
                    kling3_scene1_prompt = gr.Textbox(
                        label="Scene 1 Prompt (0-5s) — Introduction / Hook",
                        placeholder="e.g., The woman looks at the camera with a warm smile, holding the product gently in her hands...",
                        lines=2
                    )
                    kling3_scene2_prompt = gr.Textbox(
                        label="Scene 2 Prompt (5-10s) — Product Showcase",
                        placeholder="e.g., She demonstrates the product, showing its features with smooth hand movements...",
                        lines=2
                    )
                    kling3_scene3_prompt = gr.Textbox(
                        label="Scene 3 Prompt (10-15s) — Call to Action / Closing",
                        placeholder="e.g., She smiles confidently at the camera, holding the product up with a satisfied expression...",
                        lines=2
                    )
                    kling3_audio = gr.Checkbox(label="Generate Native Audio", value=False)
                    gr.Markdown("""
                    **💡 Tips for Kling 3 Multi-Prompt:**
                    - Each scene prompt describes 5 seconds of continuous action
                    - Maintain visual continuity (same person, product, setting)
                    - AI Script Generation will auto-fill these prompts
                    - Scene prompts override the main script's visual_prompt
                    """)
                
                generate_video_btn = gr.Button(
                    "🎬 Generate Video",
                    variant="primary",
                    size="lg"
                )
            
            # RIGHT COLUMN: Output
            with gr.Column(scale=1):
                gr.Markdown("### 📤 Generation Output")
                
                script_preview_box = gr.Markdown("*Generate a script to see preview...*")
                
                video_output = gr.Video(
                    label="Generated Video",
                    height=400
                )
                
                generation_info = gr.Markdown("*Ready to generate*")
        
        # ==========================================
        # EVENT HANDLERS FOR STAGE 2
        # ==========================================
        
        # Function to update Stage 2 when tab is selected or proceed is clicked
        def load_image_to_stage2(global_url, global_path, selected_edited=None):
            """Load image into Stage 2 from global state or selected file"""
            
            # Priority 1: Use global state from Stage 1 if available
            if global_path and Path(global_path).exists():
                return {
                    source_image_display: global_path,
                    stage2_image_url: global_url,
                    stage2_image_path: global_path,
                    edited_image_selector: None
                }
            
            # Priority 2: Use selected edited image
            if selected_edited:
                full_path = config.EDITED_IMAGES_DIR / selected_edited
                if full_path.exists():
                    # For edited images, we need to upload to get URL
                    # For now, use local path and upload will happen during video gen
                    return {
                        source_image_display: str(full_path),
                        stage2_image_url: None,  # Will be uploaded when needed
                        stage2_image_path: str(full_path),
                        edited_image_selector: selected_edited
                    }
            
            # Nothing available
            return {
                source_image_display: None,
                stage2_image_url: None,
                stage2_image_path: None,
                edited_image_selector: None
            }
        
        # When tab is selected, check for global state
        tabs_component.select(
            fn=load_image_to_stage2,
            inputs=[global_url_state, global_path_state],
            outputs=[source_image_display, stage2_image_url, stage2_image_path, edited_image_selector]
        )
        
        # Refresh edited images list
        def refresh_edited_list():
            return gr.update(choices=get_edited_images(config.EDITED_IMAGES_DIR))
        
        refresh_edited_btn.click(
            fn=refresh_edited_list,
            outputs=[edited_image_selector]
        )
        
        # Load selected edited image
        def load_selected_edited(selected):
            if not selected:
                return [None, None, None]
            full_path = str(config.EDITED_IMAGES_DIR / selected)
            return [full_path, None, full_path]  # path, url (None = needs upload), path
        
        load_edited_btn.click(
            fn=load_selected_edited,
            inputs=[edited_image_selector],
            outputs=[source_image_display, stage2_image_url, stage2_image_path]
        )
        
        # Also update when dropdown changes
        edited_image_selector.change(
            fn=load_selected_edited,
            inputs=[edited_image_selector],
            outputs=[source_image_display, stage2_image_url, stage2_image_path]
        )
        
        # Workflow selection changes visible settings
        def on_workflow_change(wf_value):
            is_grok = wf_value == VideoModelWorkflow.GROK_IMAGE_TO_VIDEO.value
            is_veo = wf_value == VideoModelWorkflow.VEO_31_FRAME_TO_VIDEO.value
            is_omni = wf_value == VideoModelWorkflow.OMNHUMAN_PORTRAIT.value
            is_kling3 = wf_value == VideoModelWorkflow.KLING3_MULTI_PROMPT.value
            
            return {
                grok_info_box: gr.update(visible=is_grok),
                veo_info_box: gr.update(visible=is_veo),
                omni_info_box: gr.update(visible=is_omni),
                kling3_info_box: gr.update(visible=is_kling3),
                grok_settings_box: gr.update(visible=is_grok),
                veo_settings_box: gr.update(visible=is_veo),
                omni_settings_box: gr.update(visible=is_omni),
                kling3_settings_box: gr.update(visible=is_kling3),
                last_frame_group: gr.update(visible=is_veo),
                # Auto-check "Generate Native Audio" when Kling 3 is selected
                kling3_audio: gr.update(value=True) if is_kling3 else gr.update()
            }
        
        workflow_select.change(
            fn=on_workflow_change,
            inputs=[workflow_select],
            outputs=[
                grok_info_box, veo_info_box, omni_info_box, kling3_info_box,
                grok_settings_box, veo_settings_box, omni_settings_box, kling3_settings_box,
                last_frame_group,
                kling3_audio
            ]
        )
        
        # Generate script button - auto-fills scene prompts for Kling 3
        generate_script_btn.click(
            fn=self._generate_video_script,
            inputs=[
                stage2_image_url, stage2_image_path,
                workflow_select, creative_direction, target_duration
            ],
            outputs=[
                script_json_editor, script_preview_box,
                kling3_scene1_prompt, kling3_scene2_prompt, kling3_scene3_prompt
            ]
        )
        
        # Generate video button - UPDATED to handle upload if needed
        generate_video_btn.click(
            fn=self._generate_final_video,
            inputs=[
                stage2_image_url, stage2_image_path,
                workflow_select, script_json_editor,
                last_frame_upload,
                # Grok settings
                grok_duration, grok_resolution, grok_aspect,
                # VEO settings
                veo_duration, veo_segments, veo_resolution, veo_aspect, veo_audio,
                # Omni settings
                omni_duration, omni_resolution, omni_aspect,
                # Kling 3 settings
                kling3_scene1_prompt, kling3_scene2_prompt, kling3_scene3_prompt, kling3_audio
            ],
            outputs=[video_output, generation_info]
        )
    
    def _build_help_tab(self):
        """Build help and documentation tab"""
        gr.Markdown("""
        ## 📖 Workflow Guide
        
        ### Stage 1: Image Composition
        1. **Select Avatar**: Choose from gallery or upload new person image
        2. **Select Product**: Choose from gallery or upload new product image
        3. **Edit Prompt**: Describe how to compose them (default works well)
        4. **Generate**: AI composes the images into one cohesive scene
        5. **Proceed**: Move to Stage 2 when satisfied
        
        ### Stage 2: Video Generation
        1. **Select Workflow**: Choose video model based on your needs
        2. **Generate Script**: AI analyzes image and creates optimized script
        3. **Edit Script**: Modify the JSON if needed (timing, dialogue, etc.)
        4. **Configure Settings**: Adjust model-specific parameters
        5. **Generate Video**: Create your final video
        
        ### Model Selection Guide
        
        | Model | Best For | Duration | Audio | Special Features |
        |-------|----------|----------|-------|------------------|
        | **Grok** | Simple animations | 3-15s | No | Easy to use |
        | **VEO 3.1** | Complex narratives | 8s + 7s×n | Yes | Frame continuity, extendable |
        | **OmniHuman** | Talking portraits | 3-15s | No | Realistic facial animation |
        | **Kling 3** | Story-driven ads | 15s (3×5s) | Optional | Multi-prompt continuous scenes |
        
        ### Script JSON Structure
        
        ```json
        {
          "visual_prompt": "Detailed scene description...",
          "dialogue": [
            {
              "timestamp": "0-3s",
              "text": "Spoken dialogue",
              "action": "Physical action",
              "camera": "Camera angle"
            }
          ],
          "technical_settings": {
            "duration": 8,
            "aspect_ratio": "9:16"
          }
        }
        ```
        """)
    
    # ==========================================
    # ACTION METHODS
    # ==========================================
    
    async def _generate_composed_image(
        self,
        avatar_gallery, avatar_upload, save_avatar,
        product_gallery, product_upload, save_product,
        edit_prompt, image_size, seed, enable_safety
    ):
        """Stage 1: Generate composed image from avatar + product"""
        
        try:
            # Determine avatar source
            if avatar_upload:
                avatar_path = avatar_upload
                if save_avatar:
                    avatar_path = save_upload_to_gallery(avatar_upload, config.AVATARS_DIR)
            elif avatar_gallery:
                avatar_path = str(config.AVATARS_DIR / avatar_gallery)
            else:
                return [None, "❌ Please select or upload an avatar", None, None, 
                       gr.update(visible=False)]
            
            # Determine product source
            if product_upload:
                product_path = product_upload
                if save_product:
                    product_path = save_upload_to_gallery(product_upload, config.PRODUCTS_DIR)
            elif product_gallery:
                product_path = str(config.PRODUCTS_DIR / product_gallery)
            else:
                return [None, "❌ Please select or upload a product", None, None,
                       gr.update(visible=False)]
            
            self.logger.info(f"Composing: {avatar_path} + {product_path}")
            
            # Create request
            request = ImageEditRequest(
                prompt=edit_prompt,
                image_urls=[],  # Will be filled by pipeline
                image_size=ImageSize(image_size),
                seed=int(seed) if seed else None,
                enable_safety_checker=enable_safety
            )
            
            # Process (upload + edit + download)
            result = await self.image_pipeline.process(
                avatar_path=avatar_path,
                product_path=product_path,
                edit_prompt=edit_prompt,
                image_size=ImageSize(image_size),
                seed=int(seed) if seed else None,
                enable_safety=enable_safety,
                download=True
            )
            
            info = f"""
            ✅ **Image Composition Complete**
            
            - Avatar: {Path(avatar_path).name}
            - Product: {Path(product_path).name}
            - Resolution: {image_size}
            - Saved to: `{Path(result.local_path).name}`
            
            **Ready for Stage 2: Video Generation**
            
            ➡️ Click "Proceed to Video Generation" button below
            """
            
            # Return in order: image, info, url, path, button_update
            return [
                result.local_path,           # composed_image_output
                info,                        # image_generation_info
                result.image_url,            # global_url_state
                result.local_path,           # global_path_state
                gr.update(visible=True)      # proceed_to_video_btn
            ]
            
        except Exception as e:
            self.logger.exception("Image composition failed")
            return [None, f"❌ Error: {str(e)}", None, None, gr.update(visible=False)]
    
    def _extract_scene_prompts_from_script(self, script_data: dict, workflow_value: str) -> list:
        """Extract 3 scene prompts from script data for Kling 3 auto-fill.
        
        Returns [scene1_prompt, scene2_prompt, scene3_prompt] or [gr.update(), gr.update(), gr.update()]
        if not Kling 3 workflow.
        """
        workflow = VideoModelWorkflow(workflow_value)
        
        if workflow != VideoModelWorkflow.KLING3_MULTI_PROMPT:
            # Not Kling 3 — don't touch scene textboxes
            return [gr.update(), gr.update(), gr.update()]
        
        dialogue = script_data.get("dialogue", [])
        scene_prompts = []
        
        for i, seg in enumerate(dialogue[:3]):
            # Build a rich scene prompt from action + text + camera
            action = seg.get("action", "")
            text = seg.get("text", "")
            camera = seg.get("camera", "")
            emotion = seg.get("emotion", "")
            
            parts = []
            if action:
                parts.append(action)
            if text:
                parts.append(f'Speaking: "{text}"')
            if emotion:
                parts.append(f"Emotion: {emotion}")
            if camera:
                parts.append(f"Camera: {camera}")
            
            scene_prompts.append(". ".join(parts))
        
        # Pad to 3 scenes if fewer dialogue segments
        visual_prompt = script_data.get("visual_prompt", "")
        while len(scene_prompts) < 3:
            scene_prompts.append(visual_prompt)
        
        return scene_prompts[:3]
    
    async def _generate_video_script(
        self,
        image_url, image_path,
        workflow_value, creative_direction, target_duration
    ):
        """Generate AI script based on workflow and image.
        
        Returns 5 outputs: [script_json, preview, scene1_prompt, scene2_prompt, scene3_prompt]
        Scene prompts are auto-filled for Kling 3 workflow, gr.update() for others.
        """
        
        # Check if we have an image
        if not image_path or not Path(image_path).exists():
            sample = self._get_sample_script(workflow_value)
            # Extract scene prompts from template for Kling 3
            try:
                template_data = json.loads(sample)
                scenes = self._extract_scene_prompts_from_script(template_data, workflow_value)
            except Exception:
                scenes = [gr.update(), gr.update(), gr.update()]
            return [sample, "⚠️ No composed image found. Using template script (you can edit it)."] + scenes
        
        try:
            workflow = VideoModelWorkflow(workflow_value)
            
            if self.script_generator:
                self.logger.info(f"Generating AI script for {workflow.value}")
                
                script = await self.script_generator.generate_script_from_composed_image(
                    image_path=image_path,
                    video_model=workflow,
                    creative_direction=creative_direction or None,
                    target_duration=target_duration if target_duration > 0 else None
                )
                
                # Format for editor
                script_dict = {
                    "visual_prompt": script.visual_prompt,
                    "dialogue": script.dialogue,
                    "voice_characteristics": script.voice_characteristics or {},
                    "technical_settings": script.technical_settings or {
                        "duration": target_duration or 8,
                        "aspect_ratio": "9:16",
                        "resolution": "720p"
                    },
                    "camera_directions": script.camera_directions or {},
                    "product_integration": script.product_integration or {}
                }
                
                script_json = json.dumps(script_dict, indent=2, ensure_ascii=False)
                
                preview = f"""
                ✅ **AI Script Generated for {workflow.display_name}**
                
                - Dialogue segments: {len(script.dialogue)}
                - Suggested duration: {script.technical_settings.get('duration', 'auto')}s
                - Model optimized: {script.model_optimized_for or workflow.value}
                
                **You can edit the JSON before generating video**
                """
                
                # Auto-fill scene prompts for Kling 3
                scenes = self._extract_scene_prompts_from_script(script_dict, workflow_value)
                
                return [script_json, preview] + scenes
            
            else:
                # No AI generator, use template
                sample = self._get_sample_script(workflow_value)
                try:
                    template_data = json.loads(sample)
                    scenes = self._extract_scene_prompts_from_script(template_data, workflow_value)
                except Exception:
                    scenes = [gr.update(), gr.update(), gr.update()]
                return [sample, "ℹ️ AI script generation disabled. Using template (you can edit it)."] + scenes
            
        except Exception as e:
            self.logger.exception("Script generation failed")
            sample = self._get_sample_script(workflow_value)
            try:
                template_data = json.loads(sample)
                scenes = self._extract_scene_prompts_from_script(template_data, workflow_value)
            except Exception:
                scenes = [gr.update(), gr.update(), gr.update()]
            return [sample, f"⚠️ AI generation failed: {str(e)}\n\nUsing template instead."] + scenes
    
    async def _generate_final_video(
        self,
        image_url, image_path,
        workflow_value, script_json,
        last_frame_upload,
        # Grok params
        grok_duration, grok_resolution, grok_aspect,
        # VEO params
        veo_duration, veo_segments, veo_resolution, veo_aspect, veo_audio,
        # Omni params
        omni_duration, omni_resolution, omni_aspect,
        # Kling 3 params
        kling3_scene1_prompt="", kling3_scene2_prompt="", kling3_scene3_prompt="",
        kling3_audio=False
    ):
        """Generate final video with selected workflow"""
        
        try:
            # Parse script
            try:
                script_data = json.loads(script_json)
            except json.JSONDecodeError as e:
                return [None, f"❌ Invalid JSON in script: {e}"]
            
            # Ensure we have an image URL (upload if needed)
            if not image_url and image_path and Path(image_path).exists():
                self.logger.info("Uploading image to FAL for video generation...")
                image_url = await self.video_pipeline.fal_client.upload_file(image_path)
            
            if not image_url:
                return [None, "❌ No image available for video generation. Please complete Stage 1 or select an edited image."]
            
            workflow = VideoModelWorkflow(workflow_value)
            
            # Prepare request based on workflow
            if workflow == VideoModelWorkflow.GROK_IMAGE_TO_VIDEO:
                aspect = AspectRatio(grok_aspect)
                request = VideoGenerationRequest(
                    workflow=workflow,
                    prompt=script_data.get("visual_prompt", ""),
                    first_frame_url=image_url,
                    duration=grok_duration,
                    aspect_ratio=aspect,
                    resolution=Resolution(grok_resolution),
                    generate_audio=False
                )
                
            elif workflow == VideoModelWorkflow.VEO_31_FRAME_TO_VIDEO:
                # Handle last frame
                last_frame_url = image_url
                if last_frame_upload:
                    last_url = await self.video_pipeline.fal_client.upload_file(last_frame_upload)
                    last_frame_url = last_url
                
                aspect = AspectRatio(veo_aspect)
                request = VideoGenerationRequest(
                    workflow=workflow,
                    prompt=script_data.get("visual_prompt", ""),
                    first_frame_url=image_url,
                    last_frame_url=last_frame_url,
                    duration=veo_duration,
                    aspect_ratio=aspect,
                    resolution=Resolution(veo_resolution),
                    generate_audio=veo_audio,
                    auto_extend=(veo_segments > 1),
                    num_segments=int(veo_segments)
                )
                
            elif workflow == VideoModelWorkflow.OMNHUMAN_PORTRAIT:
                aspect = AspectRatio(omni_aspect)
                request = VideoGenerationRequest(
                    workflow=workflow,
                    prompt=script_data.get("visual_prompt", ""),
                    reference_image_url=image_url,
                    first_frame_url=image_url,
                    duration=omni_duration,
                    aspect_ratio=aspect,
                    resolution=Resolution(omni_resolution),
                    generate_audio=False
                )
            
            elif workflow == VideoModelWorkflow.KLING3_MULTI_PROMPT:
                # Build multi-prompt elements from scene prompts
                # Priority: Use scene prompt textboxes; fallback to script JSON dialogue
                scene_prompts = []
                
                # Check if scene prompts are provided from the UI textboxes
                ui_prompts = [kling3_scene1_prompt, kling3_scene2_prompt, kling3_scene3_prompt]
                has_ui_prompts = any(p and p.strip() for p in ui_prompts)
                
                if has_ui_prompts:
                    # Use UI scene prompts
                    for prompt_text in ui_prompts:
                        scene_prompts.append(
                            Kling3MultiPromptElement(
                                duration="5",
                                prompt=prompt_text.strip() if prompt_text else ""
                            )
                        )
                else:
                    # Fallback: extract from script JSON dialogue segments
                    dialogue = script_data.get("dialogue", [])
                    if dialogue:
                        for i, seg in enumerate(dialogue[:3]):
                            action = seg.get("action", "")
                            text = seg.get("text", "")
                            camera = seg.get("camera", "")
                            scene_prompt = f"{action}. {text}"
                            if camera:
                                scene_prompt += f" Camera: {camera}."
                            scene_prompts.append(
                                Kling3MultiPromptElement(
                                    duration="5",
                                    prompt=scene_prompt.strip()
                                )
                            )
                    
                    # Ensure we have exactly 3 scenes
                    visual_prompt = script_data.get("visual_prompt", "")
                    while len(scene_prompts) < 3:
                        scene_prompts.append(
                            Kling3MultiPromptElement(
                                duration="5",
                                prompt=visual_prompt
                            )
                        )
                
                request = VideoGenerationRequest(
                    workflow=workflow,
                    prompt="",  # Empty for multi-prompt mode
                    first_frame_url=image_url,
                    duration=15,  # Total: 3×5s
                    multi_prompts=scene_prompts,
                    kling3_generate_audio=kling3_audio,
                    generate_audio=kling3_audio
                )
            
            self.logger.info(f"Starting video generation: {workflow.value}")
            
            # Generate
            result = await self.video_pipeline.process(request)
            
            # Build info
            info = f"""
            ✅ **Video Generation Complete**
            
            **Model:** {workflow.display_name}
            **Resolution:** {result.width}x{result.height}
            **Duration:** {result.duration:.2f}s
            **FPS:** {result.fps}
            **Has Audio:** {'Yes' if result.has_audio else 'No'}
            
            **Files:**
            - Video: `{result.file_name}`
            - Local: `{result.local_path or 'Downloaded'}`
            
            **Request ID:** `{result.request_id}`
            """
            
            if result.segments:
                info += f"\n**Segments:** {len(result.segments)} stitched"
            
            return [result.local_path or result.video_url, info]
            
        except Exception as e:
            self.logger.exception("Video generation failed")
            return [None, f"❌ Error: {str(e)}"]
    
    def _get_sample_script(self, workflow_value: str) -> str:
        """Get sample script template for manual editing"""
        
        workflow = VideoModelWorkflow(workflow_value)
        
        base_script = {
            "visual_prompt": "Professional video scene with smooth camera movement...",
            "dialogue": [
                {
                    "timestamp": "0-3s",
                    "text": "Hey everyone! Check out this amazing product.",
                    "action": "Holding product up to camera",
                    "emotion": "excited",
                    "camera": "medium shot"
                },
                {
                    "timestamp": "3-6s",
                    "text": "It's been a game changer for my daily routine.",
                    "action": "Demonstrating product use",
                    "emotion": "genuine",
                    "camera": "close-up"
                }
            ],
            "voice_characteristics": {
                "gender": "female",
                "age_range": "25-35",
                "tone": "friendly, enthusiastic",
                "pace": "moderate",
                "accent": "neutral",
                "emotion": "warm"
            },
            "technical_settings": {
                "duration": 6 if workflow not in (
                    VideoModelWorkflow.VEO_31_FRAME_TO_VIDEO,
                    VideoModelWorkflow.KLING3_MULTI_PROMPT
                ) else (15 if workflow == VideoModelWorkflow.KLING3_MULTI_PROMPT else 8),
                "resolution": "720p",
                "aspect_ratio": "9:16"
            }
        }
        
        if workflow == VideoModelWorkflow.VEO_31_FRAME_TO_VIDEO:
            base_script["dialogue"].append({
                "timestamp": "6-8s",
                "text": "You should definitely try it!",
                "action": "Smiling at camera",
                "emotion": "confident",
                "camera": "medium shot"
            })
        
        if workflow == VideoModelWorkflow.KLING3_MULTI_PROMPT:
            # Override with Kling 3 specific template (3 scenes × 5s)
            # Action fields are FULL scene prompts for Kling 3 multi-prompt API
            base_script["dialogue"] = [
                {
                    "timestamp": "0-5s",
                    "text": "Hey everyone! Check out this amazing product.",
                    "action": "The person looks directly at the camera with a warm, inviting smile while gently holding the product in both hands. Soft natural lighting highlights the product packaging. The background is a clean, modern setting. Camera starts at medium shot and slowly pushes in.",
                    "emotion": "excited",
                    "camera": "medium shot, slow push in"
                },
                {
                    "timestamp": "5-10s",
                    "text": "It's been a game changer for my daily routine.",
                    "action": "The person demonstrates the product with smooth, confident hand movements, turning it to show different angles. Their expression is genuine and enthusiastic. Close-up on the product reveals its texture and design details. Soft bokeh background keeps focus on the interaction.",
                    "emotion": "genuine",
                    "camera": "close-up on product, slight pan"
                },
                {
                    "timestamp": "10-15s",
                    "text": "You should definitely try it!",
                    "action": "The person holds the product up proudly beside their face with a confident, satisfied smile. They nod slightly as if recommending it to a friend. Camera slowly zooms out to reveal the full composition. Warm, golden-hour lighting creates an aspirational mood.",
                    "emotion": "confident",
                    "camera": "medium shot, slow zoom out"
                }
            ]
            base_script["technical_settings"]["duration"] = 15
            base_script["technical_settings"]["model"] = "kling3_multi_prompt"
            base_script["technical_settings"]["scenes"] = 3
            base_script["technical_settings"]["scene_duration"] = 5
        
        return json.dumps(base_script, indent=2, ensure_ascii=False)


def create_gradio_interface(
    image_pipeline: ImageEditingPipeline,
    video_pipeline: VideoGenerationPipeline,
    script_generator: Optional[OpenRouterClient] = None
) -> gr.Blocks:
    """Factory function"""
    interface = GradioInterface(image_pipeline, video_pipeline, script_generator)
    return interface.create_interface()