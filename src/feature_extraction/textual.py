"""
Textual feature extraction module for CrossGuard
Extracts features using CodeBERT embeddings
"""

import logging
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from typing import List, Dict, Any
import numpy as np

logger = logging.getLogger(__name__)

class TextualFeatureExtractor:
    """
    Extracts textual features from Solidity contracts using CodeBERT
    """
    
    def __init__(self, model_name: str = "microsoft/codebert-base", 
                 max_length: int = 512, output_dim: int = 256):
        """
        Initialize textual feature extractor
        
        Args:
            model_name: Pretrained CodeBERT model name
            max_length: Maximum sequence length for tokenization
            output_dim: Dimension of output feature embeddings
        """
        self.model_name = model_name
        self.max_length = max_length
        self.output_dim = output_dim
        
        # Load pretrained CodeBERT model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        
        # Projection layer to match output dimension
        self.projection = nn.Linear(self.model.config.hidden_size, output_dim)
        
        # Set model to evaluation mode
        self.model.eval()
        
        logger.info(f"Initialized TextualFeatureExtractor with model: {model_name}")
    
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
            'input_ids': encoding['input_ids'],
            'attention_mask': encoding['attention_mask']
        }
    
    def extract_features(self, code: str) -> torch.Tensor:
        """
        Extract textual features from a single contract
        
        Args:
            code: Solidity contract source code
            
        Returns:
            Textual feature embedding tensor
        """
        # Tokenize the code
        inputs = self.tokenize_code(code)
        
        with torch.no_grad():
            # Get CodeBERT embeddings
            outputs = self.model(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask']
            )
            
            # Use CLS token embedding or mean pooling
            # Here we use CLS token (first token)
            cls_embedding = outputs.last_hidden_state[:, 0, :]  # [1, hidden_size]
            
            # Project to desired output dimension
            features = self.projection(cls_embedding)  # [1, output_dim]
            
        return features.squeeze(0)  # Remove batch dimension
    
    def extract_features_with_attention(self, code: str) -> tuple:
        """
        Extract textual features along with attention weights
        
        Args:
            code: Solidity contract source code
            
        Returns:
            Tuple of (features, attention_weights)
        """
        inputs = self.tokenize_code(code)
        
        with torch.no_grad():
            # Get CodeBERT embeddings with attention
            outputs = self.model(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                output_attentions=True
            )
            
            # Extract features
            cls_embedding = outputs.last_hidden_state[:, 0, :]
            features = self.projection(cls_embedding).squeeze(0)
            
            # Extract attention weights (average across heads and layers)
            attention_weights = torch.stack(outputs.attentions)  # [layers, batch, heads, seq, seq]
            avg_attention = torch.mean(attention_weights, dim=(0, 2))  # [batch, seq, seq]
            
        return features, avg_attention.squeeze(0)
    
    def extract_batch_features(self, contracts: List[str]) -> torch.Tensor:
        """
        Extract textual features for a batch of contracts
        
        Args:
            contracts: List of contract source codes
            
        Returns:
            Batch of textual feature embeddings
        """
        features = []
        
        for i, code in enumerate(contracts):
            logger.info(f"Extracting textual features for contract {i+1}/{len(contracts)}")
            feature = self.extract_features(code)
            features.append(feature)
        
        return torch.stack(features)
    
    def extract_chunk_features(self, code_chunks: List[str]) -> torch.Tensor:
        """
        Extract features from multiple code chunks and aggregate
        
        Args:
            code_chunks: List of code chunks from a single contract
            
        Returns:
            Aggregated textual feature embedding
        """
        chunk_features = []
        
        for chunk in code_chunks:
            features = self.extract_features(chunk)
            chunk_features.append(features)
        
        if chunk_features:
            # Aggregate chunks using mean pooling
            aggregated_features = torch.mean(torch.stack(chunk_features), dim=0)
        else:
            # Handle empty chunks case
            aggregated_features = torch.zeros(self.output_dim)
        
        return aggregated_features
    
    def fine_tune_on_domain(self, contracts: List[Dict[str, Any]], 
                           labels: List[int], epochs: int = 3):
        """
        Fine-tune CodeBERT on domain-specific contracts
        
        Args:
            contracts: List of contract dictionaries with 'code' field
            labels: Vulnerability labels for contracts
            epochs: Number of training epochs
        """
        logger.info("Starting domain-specific fine-tuning")
        
        # Set model to training mode
        self.model.train()
        
        # Setup optimizer
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=2e-5)
        criterion = nn.CrossEntropyLoss()
        
        # Add classification head for fine-tuning
        num_classes = len(set(labels))
        classifier = nn.Linear(self.model.config.hidden_size, num_classes)
        
        for epoch in range(epochs):
            total_loss = 0
            
            for contract, label in zip(contracts, labels):
                optimizer.zero_grad()
                
                # Tokenize and forward pass
                inputs = self.tokenize_code(contract['code'])
                outputs = self.model(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask']
                )
                
                # Classification
                cls_output = outputs.last_hidden_state[:, 0, :]
                logits = classifier(cls_output)
                
                # Compute loss
                loss = criterion(logits, torch.tensor([label]))
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            avg_loss = total_loss / len(contracts)
            logger.info(f"Epoch {epoch+1}/{epochs}, Average Loss: {avg_loss:.4f}")
        
        # Set back to evaluation mode
        self.model.eval()
        logger.info("Fine-tuning completed") 