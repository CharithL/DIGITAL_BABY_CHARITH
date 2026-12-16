"""CHARITH's language learner. Stage A: the sequence learner (statistics before meaning)."""
from .config import load_config
from .sequence import SequenceLearner

__all__ = ["SequenceLearner", "load_config"]
