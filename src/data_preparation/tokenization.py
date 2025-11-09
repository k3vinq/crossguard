"""
Tokenization module for CrossGuard
Handles tokenization, chunking and padding of cleaned Solidity code
"""

import logging
from typing import List, Dict, Any, Tuple
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

class ContractTokenizer:
    """
    Tokenizes Solidity contracts for model input
    """
    
    def __init__(self, model_name: str = "microsoft/codebert-base", max_length: int = 2048):
        """
        Initialize tokenizer
        
        Args:
            model_name: Pretrained model name for tokenizer
            max_length: Maximum sequence length for chunking
        """
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_length = max_length
        logger.info(f"Initialized tokenizer with model: {model_name}, max_length: {max_length}")
    
    def tokenize_code(self, code: str) -> Dict[str, Any]:
        """
        Tokenize a single piece of code
        
        Args:
            code: Cleaned Solidity contract code
            
        Returns:
            Dictionary with tokenized inputs
        """
        encoding = self.tokenizer(
            code,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'],
            'attention_mask': encoding['attention_mask'],
            'original_length': len(self.tokenizer.tokenize(code))
        }
    
    def chunk_long_code(self, code: str, overlap: int = 100) -> List[str]:
        """
        Split long code into overlapping chunks
        
        Args:
            code: Source code to chunk
            overlap: Number of tokens to overlap between chunks
            
        Returns:
            List of code chunks
        """
        tokens = self.tokenizer.tokenize(code)
        
        if len(tokens) <= self.max_length:
            return [code]
        
        chunks = []
        stride = self.max_length - overlap
        
        for i in range(0, len(tokens), stride):
            chunk_tokens = tokens[i:i + self.max_length]
            chunk_text = self.tokenizer.convert_tokens_to_string(chunk_tokens)
            chunks.append(chunk_text)
            
            # Break if we've covered all tokens
            if i + self.max_length >= len(tokens):
                break
                
        return chunks
    
    def tokenize_batch(self, contracts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Tokenize a batch of contracts
        
        Args:
            contracts: List of contract dictionaries with 'code' field
            
        Returns:
            List of contracts with tokenized data
        """
        tokenized_contracts = []
        
        for i, contract in enumerate(contracts):
            logger.info(f"Tokenizing contract {i+1}/{len(contracts)}")
            
            code = contract['code']
            chunks = self.chunk_long_code(code)
            
            contract_data = contract.copy()
            contract_data['chunks'] = []
            
            for chunk in chunks:
                tokenized_chunk = self.tokenize_code(chunk)
                contract_data['chunks'].append(tokenized_chunk)
            
            contract_data['num_chunks'] = len(chunks)
            tokenized_contracts.append(contract_data)
            
        return tokenized_contracts
    
    def prepare_few_shot_data(self, contracts: List[Dict[str, Any]], 
                            support_size: int, query_size: int) -> Tuple[List, List]:
        """
        Prepare data for few-shot learning setup
        
        Args:
            contracts: Tokenized contracts with labels
            support_size: Number of examples per class in support set
            query_size: Number of examples per class in query set
            
        Returns:
            Tuple of (support_set, query_set)
        """
        # Group contracts by vulnerability class
        classes = {}
        for contract in contracts:
            label = contract.get('vulnerability_type', 'unknown')
            if label not in classes:
                classes[label] = []
            classes[label].append(contract)
        
        support_set = []
        query_set = []
        
        for label, contract_list in classes.items():
            if len(contract_list) >= support_size + query_size:
                support_set.extend(contract_list[:support_size])
                query_set.extend(contract_list[support_size:support_size + query_size])
            else:
                logger.warning(f"Not enough samples for class {label}: {len(contract_list)}")
        
        logger.info(f"Created support set: {len(support_set)} samples")
        logger.info(f"Created query set: {len(query_set)} samples")
        
        return support_set, query_set 