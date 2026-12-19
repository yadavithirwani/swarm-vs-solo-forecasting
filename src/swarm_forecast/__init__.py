"""swarm-forecast: solo vs vote vs swarm for forecasting agents."""
from .agents import Board, Habits, OverconfidentAgent, Post, StatAgent
from .topologies import Result, solo, swarm, vote

__all__ = ["Board", "Habits", "OverconfidentAgent", "Post", "StatAgent", "Result", "solo", "swarm", "vote"]
__version__ = "0.1.0"
