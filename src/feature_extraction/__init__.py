"""Feature extraction module for CrossGuard"""

from .structural import StructuralFeatureExtractor
from .textual import TextualFeatureExtractor
from .interaction import InteractionFeatureExtractor

__all__ = [
    "StructuralFeatureExtractor",
    "TextualFeatureExtractor", 
    "InteractionFeatureExtractor"
] 