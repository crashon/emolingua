"""
EmoLingua - Real-time emotion translation using speech and facial recognition
"""

from .speech.processor import SpeechProcessor
from .facial.analyzer import FacialAnalyzer
from .fusion.adaptive_fusion import AdaptiveEmotionFusion
from .database.session import SessionManager

__version__ = "0.1.0"