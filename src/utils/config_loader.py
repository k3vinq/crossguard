"""
Configuration loader utility for CrossGuard
Handles loading and validation of configuration files
"""

import yaml
import os
import logging
from typing import Dict, Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

class ConfigLoader:
    """
    Configuration loader and validator
    """
    
    def __init__(self, config_dir: str = "configs"):
        """
        Initialize config loader
        
        Args:
            config_dir: Directory containing config files
        """
        self.config_dir = Path(config_dir)
        
    def load_config(self, config_name: str) -> Dict[str, Any]:
        """
        Load configuration from YAML file
        
        Args:
            config_name: Name of config file (without .yaml extension)
            
        Returns:
            Configuration dictionary
        """
        config_path = self.config_dir / f"{config_name}.yaml"
        
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(config_path, 'r') as file:
            config = yaml.safe_load(file)
        
        logger.info(f"Loaded configuration from {config_path}")
        return config
    
    def validate_config(self, config: Dict[str, Any], 
                       required_keys: list) -> bool:
        """
        Validate configuration has required keys
        
        Args:
            config: Configuration dictionary
            required_keys: List of required keys
            
        Returns:
            True if valid, False otherwise
        """
        missing_keys = []
        
        for key in required_keys:
            if key not in config:
                missing_keys.append(key)
        
        if missing_keys:
            logger.error(f"Missing required config keys: {missing_keys}")
            return False
        
        return True
    
    def merge_configs(self, base_config: Dict[str, Any], 
                     override_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Merge two configurations with override taking precedence
        
        Args:
            base_config: Base configuration
            override_config: Override configuration
            
        Returns:
            Merged configuration
        """
        merged = base_config.copy()
        
        for key, value in override_config.items():
            if isinstance(value, dict) and key in merged:
                merged[key] = self.merge_configs(merged[key], value)
            else:
                merged[key] = value
        
        return merged

def load_default_config() -> Dict[str, Any]:
    """
    Load default configuration
    
    Returns:
        Default configuration dictionary
    """
    default_config = {
        'model': {
            'feature_dim': 256,
            'hidden_dim': 128,
            'n_way': 5,
            'k_shot': 1
        },
        'training': {
            'n_episodes': 1000,
            'n_query': 15,
            'learning_rate': 1e-3,
            'batch_size': 32
        },
        'data': {
            'max_length': 2048,
            'tokenizer_model': 'microsoft/codebert-base',
            'data_dir': 'data'
        },
        'evaluation': {
            'n_test_episodes': 100,
            'metrics': ['accuracy', 'precision', 'recall', 'f1']
        }
    }
    
    return default_config 