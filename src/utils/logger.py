"""
Logging utility for CrossGuard
Provides consistent logging setup across all modules
"""

import logging
import os
import sys
from datetime import datetime
from typing import Optional

def setup_logger(name: str = "crossguard", 
                level: str = "INFO",
                log_file: Optional[str] = None,
                log_dir: str = "logs") -> logging.Logger:
    """
    Setup logger with consistent formatting
    
    Args:
        name: Logger name
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional log file name
        log_dir: Directory for log files
        
    Returns:
        Configured logger instance
    """
    # Create logs directory if it doesn't exist
    if log_file and not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, level.upper()))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        file_path = os.path.join(log_dir, log_file)
        file_handler = logging.FileHandler(file_path)
        file_handler.setLevel(getattr(logging, level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger

def get_experiment_logger(experiment_name: str, 
                         log_dir: str = "logs/experiments") -> logging.Logger:
    """
    Get logger for experiment tracking
    
    Args:
        experiment_name: Name of the experiment
        log_dir: Directory for experiment logs
        
    Returns:
        Experiment logger
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = f"{experiment_name}_{timestamp}.log"
    
    return setup_logger(
        name=f"crossguard.{experiment_name}",
        level="INFO",
        log_file=log_file,
        log_dir=log_dir
    ) 