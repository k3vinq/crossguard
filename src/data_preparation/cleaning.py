"""
Data cleaning module for CrossGuard
Handles preprocessing of Solidity smart contracts
"""

import re
import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

class ContractCleaner:
    """
    Cleans Solidity smart contract source code for analysis
    """
    
    def __init__(self):
        self.comment_patterns = [
            r'//.*',           # Single line comments
            r'/\*[\s\S]*?\*/' # Multi-line comments
        ]
        
    def remove_comments(self, code: str) -> str:
        """Remove all comments from Solidity code"""
        for pattern in self.comment_patterns:
            code = re.sub(pattern, '', code)
        return code
    
    def normalize_identifiers(self, code: str) -> str:
        """Normalize variable and function names for consistent analysis"""
        # Basic identifier normalization - can be extended
        # Replace multiple spaces with single space
        code = re.sub(r'\s+', ' ', code)
        return code.strip()
    
    def remove_whitespace(self, code: str) -> str:
        """Remove excessive whitespace while preserving structure"""
        # Remove empty lines
        lines = [line.strip() for line in code.split('\n') if line.strip()]
        return '\n'.join(lines)
    
    def clean_contract(self, contract_code: str) -> str:
        """
        Full cleaning pipeline for a single contract
        
        Args:
            contract_code: Raw Solidity contract source code
            
        Returns:
            Cleaned contract code
        """
        logger.info("Starting contract cleaning process")
        
        # Step 1: Remove comments
        cleaned = self.remove_comments(contract_code)
        
        # Step 2: Normalize identifiers
        cleaned = self.normalize_identifiers(cleaned)
        
        # Step 3: Remove excessive whitespace
        cleaned = self.remove_whitespace(cleaned)
        
        logger.info("Contract cleaning completed")
        return cleaned
    
    def clean_batch(self, contracts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Clean a batch of contracts
        
        Args:
            contracts: List of contract dictionaries with 'code' field
            
        Returns:
            List of contracts with cleaned code
        """
        cleaned_contracts = []
        
        for i, contract in enumerate(contracts):
            logger.info(f"Cleaning contract {i+1}/{len(contracts)}")
            
            cleaned_contract = contract.copy()
            cleaned_contract['code'] = self.clean_contract(contract['code'])
            cleaned_contracts.append(cleaned_contract)
            
        return cleaned_contracts 