import logging
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from typing import List, Dict, Any, Optional
import numpy as np

logger = logging.getLogger(__name__)

class TextualFeatureExtractor:
    
    def __init__(
        self, 
        model_name: str = "microsoft/codebert-base", 
        max_length: int = 512,
        pooling: str = "cls",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.pooling = pooling
        self.device = device
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        
        self.model.eval()
        
        self.output_dim = self.model.config.hidden_size
        
        logger.info(f"Initialized TextualFeatureExtractor with model: {model_name}, pooling: {pooling}, device: {device}")
    
    def tokenize_code(self, code: str) -> Dict[str, torch.Tensor]:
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
        inputs = self.tokenize_code(code)
        
        with torch.no_grad():
            outputs = self.model(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask']
            )
            
            if self.pooling == "cls":
                features = outputs.last_hidden_state[:, 0, :]
            elif self.pooling == "mean":
                mask = inputs['attention_mask'].unsqueeze(-1)
                hidden = outputs.last_hidden_state
                masked_hidden = hidden * mask
                features = masked_hidden.sum(dim=1) / mask.sum(dim=1)
            else:
                raise ValueError(f"Unknown pooling method: {self.pooling}")
            
        return features.squeeze(0)
    
    def extract_batch_features(self, contracts: List[str]) -> torch.Tensor:
        features = []
        
        for i, code in enumerate(contracts):
            logger.info(f"Extracting textual features for contract {i+1}/{len(contracts)}")
            try:
                feature = self.extract_features(code)
                features.append(feature)
            except Exception as e:
                logger.error(f"Failed to extract textual features from contract {i}: {e}")
                features.append(torch.zeros(self.output_dim, device=self.device))
        
        return torch.stack(features)
