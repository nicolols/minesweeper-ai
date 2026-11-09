"""
Agent registry used by the CLI.
Add new agents here once implementation is complete.
"""

from .base import Agent
from .csp_agent import CSPAgent
from .local_prob_agent import LocalProbAgent
from .random_agent import RandomAgent
from .rules_agent import RulesAgent

REGISTRY = {
    "random": RandomAgent,
    # "rules": RulesAgent,
    # "local_prob": LocalProbAgent,
    # "csp": CSPAgent,
}

__all__ = ["Agent", "RandomAgent", "RulesAgent", "LocalProbAgent", "CSPAgent", "REGISTRY"]
