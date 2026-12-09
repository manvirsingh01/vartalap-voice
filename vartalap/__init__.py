"""Vartalap: voice-cloning TTS engine (VoxCPM-compatible architecture, fine-tunable on your own data)."""

from .config import ModelConfig
from .engine import GenerationSettings, Voice, VoiceEngine

__all__ = ["ModelConfig", "VoiceEngine", "Voice", "GenerationSettings"]
__version__ = "0.1.0"
