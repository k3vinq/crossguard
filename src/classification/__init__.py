"""
Classification module for CrossGuard
Few-shot learning with prototypical networks
"""

from .prototypical_net import FewShotLearner, PrototypicalNetwork

__all__ = [
    "FewShotLearner",
    "PrototypicalNetwork"
] 


from .prototypical_net import PrototypicalNetwork, FewShotLearner

__all__ = ["PrototypicalNetwork", "FewShotLearner"] 