"""
Interaction feature extraction module for CrossGuard
Detects cross-chain primitives and interaction patterns
"""

import logging
import re
import torch
import numpy as np
from typing import List, Dict, Any, Set, Tuple
from collections import defaultdict

logger = logging.getLogger(__name__)

class CrossChainPrimitivesDetector:
    """
    Detects cross-chain interaction primitives in Solidity contracts
    """
    
    def __init__(self):
        # Cross-chain bridge patterns
        self.bridge_patterns = [
            r'bridge\w*\(',
            r'lock\w*\(',
            r'unlock\w*\(',
            r'deposit\w*\(',
            r'withdraw\w*\(',
            r'mint\w*\(',
            r'burn\w*\('
        ]
        
        # Cross-chain communication patterns
        self.communication_patterns = [
            r'sendMessage\w*\(',
            r'receiveMessage\w*\(',
            r'relay\w*\(',
            r'execute\w*\(',
            r'verify\w*\('
        ]
        
        # Oracle and price feed patterns
        self.oracle_patterns = [
            r'getPrice\w*\(',
            r'latestRoundData\w*\(',
            r'oracle\w*\.',
            r'aggregator\w*\.',
            r'chainlink\w*\.'
        ]
        
        # Multi-signature patterns
        self.multisig_patterns = [
            r'multiSig\w*',
            r'threshold\w*',
            r'signatures\w*',
            r'signers\w*',
            r'quorum\w*'
        ]
        
        # Time-based patterns (common in cross-chain)
        self.timelock_patterns = [
            r'timelock\w*',
            r'delay\w*',
            r'timestamp\w*',
            r'block\.timestamp',
            r'now\s'
        ]
        
        # Merkle proof patterns
        self.merkle_patterns = [
            r'merkle\w*',
            r'proof\w*',
            r'root\w*',
            r'verify\w*Proof'
        ]
        
        # All patterns combined
        self.all_patterns = {
            'bridge': self.bridge_patterns,
            'communication': self.communication_patterns,
            'oracle': self.oracle_patterns,
            'multisig': self.multisig_patterns,
            'timelock': self.timelock_patterns,
            'merkle': self.merkle_patterns
        }
    
    def detect_primitives(self, code: str) -> Dict[str, int]:
        """
        Detect cross-chain primitives in contract code
        
        Args:
            code: Solidity contract source code
            
        Returns:
            Dictionary with primitive counts
        """
        primitive_counts = {}
        
        for primitive_type, patterns in self.all_patterns.items():
            count = 0
            for pattern in patterns:
                matches = re.findall(pattern, code, re.IGNORECASE)
                count += len(matches)
            primitive_counts[primitive_type] = count
        
        return primitive_counts
    
    def extract_function_calls(self, code: str) -> List[str]:
        """
        Extract all function calls from contract code
        
        Args:
            code: Solidity contract source code
            
        Returns:
            List of function call names
        """
        # Pattern to match function calls
        function_call_pattern = r'(\w+)\s*\('
        matches = re.findall(function_call_pattern, code)
        
        # Filter out common keywords that aren't function calls
        keywords = {'if', 'for', 'while', 'require', 'assert', 'revert'}
        function_calls = [match for match in matches if match.lower() not in keywords]
        
        return function_calls
    
    def analyze_external_calls(self, code: str) -> Dict[str, Any]:
        """
        Analyze external contract calls and interactions
        
        Args:
            code: Solidity contract source code
            
        Returns:
            Dictionary with external call analysis
        """
        # Pattern for external calls
        external_call_pattern = r'(\w+)\.(\w+)\s*\('
        external_calls = re.findall(external_call_pattern, code)
        
        # Pattern for delegatecalls
        delegatecall_pattern = r'delegatecall\s*\('
        delegatecalls = len(re.findall(delegatecall_pattern, code, re.IGNORECASE))
        
        # Pattern for staticcalls
        staticcall_pattern = r'staticcall\s*\('
        staticcalls = len(re.findall(staticcall_pattern, code, re.IGNORECASE))
        
        return {
            'external_calls': external_calls,
            'external_call_count': len(external_calls),
            'delegatecalls': delegatecalls,
            'staticcalls': staticcalls
        }
    
    def detect_reentrancy_patterns(self, code: str) -> Dict[str, Any]:
        """
        Detect potential reentrancy patterns
        
        Args:
            code: Solidity contract source code
            
        Returns:
            Dictionary with reentrancy pattern analysis
        """
        # Check for external calls before state changes
        has_external_call = bool(re.search(r'\.call\s*\(', code))
        has_transfer = bool(re.search(r'\.transfer\s*\(', code))
        has_send = bool(re.search(r'\.send\s*\(', code))
        
        # Check for reentrancy guards
        has_reentrancy_guard = bool(re.search(r'nonReentrant|mutex|lock', code, re.IGNORECASE))
        
        return {
            'has_external_call': has_external_call,
            'has_transfer': has_transfer,
            'has_send': has_send,
            'has_reentrancy_guard': has_reentrancy_guard,
            'reentrancy_risk': (has_external_call or has_transfer or has_send) and not has_reentrancy_guard
        }

class InteractionFeatureExtractor:
    """
    Main class for extracting interaction features from contracts
    """
    
    def __init__(self, output_dim: int = 256):
        self.output_dim = output_dim
        self.primitives_detector = CrossChainPrimitivesDetector()
        
        # Define feature dimensions
        self.primitive_types = list(self.primitives_detector.all_patterns.keys())
        self.base_features = len(self.primitive_types) + 10  # +10 for additional features
        
    def extract_features(self, code: str) -> torch.Tensor:
        """
        Extract interaction features from a single contract
        
        Args:
            code: Solidity contract source code
            
        Returns:
            Interaction feature embedding tensor
        """
        features = []
        
        # 1. Cross-chain primitive counts
        primitive_counts = self.primitives_detector.detect_primitives(code)
        for primitive_type in self.primitive_types:
            features.append(primitive_counts.get(primitive_type, 0))
        
        # 2. External call analysis
        external_analysis = self.primitives_detector.analyze_external_calls(code)
        features.extend([
            external_analysis['external_call_count'],
            external_analysis['delegatecalls'],
            external_analysis['staticcalls']
        ])
        
        # 3. Reentrancy analysis
        reentrancy_analysis = self.primitives_detector.detect_reentrancy_patterns(code)
        features.extend([
            int(reentrancy_analysis['has_external_call']),
            int(reentrancy_analysis['has_transfer']),
            int(reentrancy_analysis['has_send']),
            int(reentrancy_analysis['has_reentrancy_guard']),
            int(reentrancy_analysis['reentrancy_risk'])
        ])
        
        # 4. Function complexity metrics
        function_calls = self.primitives_detector.extract_function_calls(code)
        features.extend([
            len(function_calls),  # Total function calls
            len(set(function_calls))  # Unique function calls
        ])
        
        # Convert to tensor and normalize
        feature_tensor = torch.tensor(features, dtype=torch.float32)
        
        # Expand to match output dimension if needed
        if len(features) < self.output_dim:
            padding = torch.zeros(self.output_dim - len(features))
            feature_tensor = torch.cat([feature_tensor, padding])
        elif len(features) > self.output_dim:
            feature_tensor = feature_tensor[:self.output_dim]
        
        return feature_tensor
    
    def extract_batch_features(self, contracts: List[str]) -> torch.Tensor:
        """
        Extract interaction features for a batch of contracts
        
        Args:
            contracts: List of contract source codes
            
        Returns:
            Batch of interaction feature embeddings
        """
        features = []
        
        for i, code in enumerate(contracts):
            logger.info(f"Extracting interaction features for contract {i+1}/{len(contracts)}")
            feature = self.extract_features(code)
            features.append(feature)
        
        return torch.stack(features)
    
    def analyze_cross_chain_patterns(self, code: str) -> Dict[str, Any]:
        """
        Comprehensive analysis of cross-chain interaction patterns
        
        Args:
            code: Solidity contract source code
            
        Returns:
            Detailed analysis dictionary
        """
        analysis = {
            'primitives': self.primitives_detector.detect_primitives(code),
            'external_calls': self.primitives_detector.analyze_external_calls(code),
            'reentrancy': self.primitives_detector.detect_reentrancy_patterns(code),
            'function_calls': self.primitives_detector.extract_function_calls(code)
        }
        
        # Calculate risk scores
        analysis['risk_scores'] = {
            'cross_chain_risk': sum(analysis['primitives'].values()) > 0,
            'external_call_risk': analysis['external_calls']['external_call_count'] > 5,
            'reentrancy_risk': analysis['reentrancy']['reentrancy_risk'],
            'complexity_risk': len(analysis['function_calls']) > 20
        }
        
        return analysis
    
    def get_feature_names(self) -> List[str]:
        """
        Get names of all extracted features
        
        Returns:
            List of feature names
        """
        feature_names = []
        
        # Primitive features
        for primitive_type in self.primitive_types:
            feature_names.append(f'{primitive_type}_count')
        
        # External call features
        feature_names.extend([
            'external_call_count',
            'delegatecalls',
            'staticcalls'
        ])
        
        # Reentrancy features
        feature_names.extend([
            'has_external_call',
            'has_transfer',
            'has_send',
            'has_reentrancy_guard',
            'reentrancy_risk'
        ])
        
        # Complexity features
        feature_names.extend([
            'total_function_calls',
            'unique_function_calls'
        ])
        
        return feature_names 