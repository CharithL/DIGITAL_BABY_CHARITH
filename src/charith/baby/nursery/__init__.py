"""Milestone 1, the nursery: a small world, a caregiver loop and full logs.

The caregiver is the parent and never the brain: its words reach CHARITH only as a stream of
speech sounds, and its actions only as changes in the world.
"""
from .config import load_config
from .session import run_session

__all__ = ["load_config", "run_session"]
