# Multi-Model Video Generation Pipeline

Production-grade video generation system supporting Grok, VEO 3.1, and OmniHuman models with AI-powered script generation via Kimi K2.

## Features

- **Multi-Model Support**: Grok Image-to-Video, VEO 3.1 Frame-to-Video, OmniHuman Portrait
- **AI Script Generation**: Kimi K2 vision analysis for automatic script creation
- **Image Editing**: SeeDream v4.5 for avatar+product composition
- **Video Stitching**: FFmpeg integration for VEO 3.1 extended videos
- **Production Logging**: Comprehensive logging with rotation

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Install FFmpeg
# Ubuntu/Debian: sudo apt-get install ffmpeg
# macOS: brew install ffmpeg
# Windows: download from ffmpeg.org

# Configure environment
cp .env.example .env
# Edit .env with your API keys