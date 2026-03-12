"""
Textual feature extraction module for CrossGuard
Extracts features using CodeBERT embeddings
Paper-aligned: outputs raw CodeBERT embedding (768-d), projection happens in fusion
"""

import logging
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from typing import List, Dict, Any, Optional
import numpy as np

logger = logging.getLogger(__name__)

class TextualFeatureExtractor:
    """
    Extracts textual features from Solidity contracts using CodeBERT
    """
    
    def __init__(
        self, 
        model_name: str = "microsoft/codebert-base", 
        max_length: int = 512,
        pooling: str = "cls",  # cls or mean
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Initialize textual feature extractor
        
        Args:
            model_name: Pretrained CodeBERT model name
            max_length: Maximum sequence length for tokenization
            pooling: Pooling strategy (cls or mean)
            device: Device for computation
        """
        self.model_name = model_name
        self.max_length = max_length
        self.pooling = pooling
        self.device = device
        
        # Load pretrained CodeBERT model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        
        # Set model to evaluation mode
        self.model.eval()
        
        # Output dimension is CodeBERT hidden size (768)
        self.output_dim = self.model.config.hidden_size
        
        logger.info(f"Initialized TextualFeatureExtractor with model: {model_name}, pooling: {pooling}, device: {device}")
    
    def tokenize_code(self, code: str) -> Dict[str, torch.Tensor]:
        """
        Tokenize Solidity code for CodeBERT input
        
        Args:
            code: Solidity contract source code
            
        Returns:
            Dictionary with tokenized inputs
        """
        # Tokenize the code
        encoding = self.tokenizer(
            code,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].to(self.device),
            'attention_mask': encoding['attention_mask'].to(self.device)
        }
    
    def extract_features(self, code: str) -> torch.Tensor:
        """
        Extract textual features from a single contract
        
        Args:
            code: Solidity contract source code
            
        Returns:
            Textual feature embedding tensor [output_dim] (768-d for CodeBERT)
        """
        # Tokenize the code
        inputs = self.tokenize_code(code)
        
        with torch.no_grad():
            # Get CodeBERT embeddings
            outputs = self.model(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask']
            )
            
            if self.pooling == "cls":
                # Use CLS token embedding (first token)
                features = outputs.last_hidden_state[:, 0, :]  # [1, 768]
            elif self.pooling == "mean":
                # Use mean pooling over all tokens
                mask = inputs['attention_mask'].unsqueeze(-1)  # [1, seq_len, 1]
                hidden = outputs.last_hidden_state  # [1, seq_len, 768]
                masked_hidden = hidden * mask
                features = masked_hidden.sum(dim=1) / mask.sum(dim=1)  # [1, 768]
            else:
                raise ValueError(f"Unknown pooling method: {self.pooling}")
            
        return features.squeeze(0)  # Remove batch dimension -> [768]
    
    def extract_batch_features(self, contracts: List[str]) -> torch.Tensor:
        """
        Extract textual features for a batch of contracts
        
        Args:
            contracts: List of contract source codes
            
        Returns:
            Batch of textual feature embeddings [batch_size, 768]
        """
        features = []
        
        for i, code in enumerate(contracts):
            logger.info(f"Extracting textual features for contract {i+1}/{len(contracts)}")
            try:
                feature = self.extract_features(code)
                features.append(feature)
            except Exception as e:
                logger.error(f"Failed to extract textual features from contract {i}: {e}")
                # Fallback to zero embedding
                features.append(torch.zeros(self.output_dim, device=self.device))
        
        return torch.stack(features) 