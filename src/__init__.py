"""
CrossGuard: Cross-Chain Smart Contract Vulnerability Detection Framework
"""

__version__ = "1.0.0"
__author__ = "CrossGuard Team"
__email__ = "contact@crossguard.ai"

from .utils.logger import setup_logger
from .utils.config_loader import ConfigLoader, load_default_config

# Setup default logger
logger = setup_logger("crossguard")

__all__ = [
    "setup_logger",
    "ConfigLoader", 
    "load_default_config",
    "logger"
] 