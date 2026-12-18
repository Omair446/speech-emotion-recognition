"""speechemotion: recognise the emotion in a spoken audio clip."""
from .audio import load_audio
from .model import EMOTIONS, EmotionClassifier
from .predictor import EmotionRecognizer, Result, Segment

__all__ = ["EMOTIONS", "EmotionClassifier", "EmotionRecognizer", "Result", "Segment", "load_audio"]
__version__ = "1.0.0"
