"""
Data loading utilities for CrossGuard
Handles loading and preprocessing of vulnerability datasets
"""

import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import torch

logger = logging.getLogger(__name__)

class VulnerabilityDataLoader:
    """
    Loader for vulnerability datasets
    """
    
    def __init__(self, data_dir: str = "data"):
        """
        Initialize data loader
        
        Args:
            data_dir: Root directory for data
        """
        self.data_dir = Path(data_dir)
        self.vulndb_dir = self.data_dir / "CrossChain-VulnDB"
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        
        logger.info(f"Initialized VulnerabilityDataLoader with data_dir: {data_dir}")
    
    def load_solidity_file(self, filepath: str) -> Dict[str, Any]:
        """
        Load a single Solidity contract file
        
        Args:
            filepath: Path to Solidity file
            
        Returns:
            Dictionary with contract information
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Contract file not found: {filepath}")
        
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            code = f.read()
        
        return {
            'filename': filepath.name,
            'filepath': str(filepath),
            'code': code,
            'size': len(code)
        }
    
    def load_labeled_contracts(self, directory: str) -> List[Dict[str, Any]]:
        """
        Load labeled contracts from a directory
        
        Args:
            directory: Directory containing labeled contracts
            
        Returns:
            List of contract dictionaries with labels
        """
        directory = Path(directory)
        
        if not directory.exists():
            logger.warning(f"Directory not found: {directory}")
            return []
        
        contracts = []
        
        # Find all Solidity files
        sol_files = list(directory.glob("**/*.sol"))
        
        logger.info(f"Found {len(sol_files)} Solidity files in {directory}")
        
        for sol_file in sol_files:
            try:
                contract = self.load_solidity_file(sol_file)
                
                # Extract vulnerability type from filename
                vulnerability_type = self._extract_vulnerability_from_filename(sol_file.name)
                contract['vulnerability_type'] = vulnerability_type
                
                # Extract additional metadata from filename
                contract['metadata'] = self._parse_filename_metadata(sol_file.name)
                
                contracts.append(contract)
                
            except Exception as e:
                logger.error(f"Error loading {sol_file}: {e}")
                continue
        
        return contracts
    
    def _extract_vulnerability_from_filename(self, filename: str) -> str:
        """
        Extract vulnerability type from filename
        
        Args:
            filename: Contract filename
            
        Returns:
            Vulnerability type string
        """
        filename_lower = filename.lower()
        
        # Common vulnerability patterns in filenames
        if 'reentrancy' in filename_lower:
            return 'Reentrancy'
        elif 'bridge' in filename_lower or 'chainswap' in filename_lower or 'multichain' in filename_lower:
            return 'Cross-chain Bridge Attack'
        elif 'oracle' in filename_lower or 'price' in filename_lower:
            return 'Oracle Manipulation'
        elif 'access' in filename_lower or 'permission' in filename_lower:
            return 'Access Control'
        elif 'overflow' in filename_lower or 'underflow' in filename_lower:
            return 'Integer Overflow/Underflow'
        elif 'passport' in filename_lower or 'meter' in filename_lower:
            return 'Cross-chain Bridge Attack'
        elif 'nerve' in filename_lower or 'poly' in filename_lower:
            return 'Cross-chain Bridge Attack'
        else:
            return 'Unknown'
    
    def _parse_filename_metadata(self, filename: str) -> Dict[str, Any]:
        """
        Parse metadata from filename
        
        Args:
            filename: Contract filename
            
        Returns:
            Metadata dictionary
        """
        metadata = {}
        
        # Parse date from filename (e.g., ChainSwap20210711)
        import re
        date_match = re.search(r'(\d{8})', filename)
        if date_match:
            metadata['date'] = date_match.group(1)
        
        # Parse project name (first part before date or underscore)
        parts = filename.split('_')[0]
        metadata['project'] = parts
        
        # Check if it's labeled
        metadata['is_labeled'] = 'label' in filename.lower()
        
        return metadata
    
    def load_crosschain_vulndb(self) -> Dict[str, List[Dict[str, Any]]]:
        """
        Load CrossChain Vulnerability Database
        
        Returns:
            Dictionary with dataset splits
        """
        datasets = {}
        
        # Load manually labeled dataset
        labeled_dir = self.vulndb_dir / "Manually-labeled CCV dataset"
        if labeled_dir.exists():
            datasets['labeled'] = self.load_labeled_contracts(labeled_dir)
            logger.info(f"Loaded {len(datasets['labeled'])} labeled contracts")
        
        # Load FSE24-SmartAxe dataset
        smartaxe_dir = self.vulndb_dir / "FSE24-SmartAxe" / "DataSet"
        if smartaxe_dir.exists():
            datasets['smartaxe'] = self.load_labeled_contracts(smartaxe_dir)
            logger.info(f"Loaded {len(datasets.get('smartaxe', []))} SmartAxe contracts")
        
        # Load safe contracts
        safe_dir = self.vulndb_dir / "Safe contract dataset"
        if safe_dir.exists():
            datasets['safe'] = self.load_labeled_contracts(safe_dir)
            # Mark safe contracts
            for contract in datasets.get('safe', []):
                contract['vulnerability_type'] = 'Safe'
            logger.info(f"Loaded {len(datasets.get('safe', []))} safe contracts")
        
        return datasets
    
    def load_smartbugs_wild(self) -> List[Dict[str, Any]]:
        """
        Load SmartBugs-Wild dataset
        
        Returns:
            List of contract dictionaries
        """
        smartbugs_dir = self.data_dir.parent / "Dataset" / "smartbugs-wild"
        contracts_dir = smartbugs_dir / "contracts"
        
        if not contracts_dir.exists():
            logger.warning(f"SmartBugs-Wild directory not found: {contracts_dir}")
            return []
        
        contracts = self.load_labeled_contracts(contracts_dir)
        
        # Load metadata if available
        balances_file = smartbugs_dir / "balances.json"
        if balances_file.exists():
            with open(balances_file, 'r') as f:
                balances = json.load(f)
                # Add balance information to contracts
                for contract in contracts:
                    filename = contract['filename']
                    if filename in balances:
                        contract['balance'] = balances[filename]
        
        logger.info(f"Loaded {len(contracts)} contracts from SmartBugs-Wild")
        return contracts
    
    def prepare_few_shot_dataset(self, contracts: List[Dict[str, Any]], 
                                n_way: int = 5, k_shot: int = 1, 
                                n_query: int = 15) -> Dict[str, Any]:
        """
        Prepare dataset for few-shot learning
        
        Args:
            contracts: List of contract dictionaries
            n_way: Number of classes per episode
            k_shot: Number of support examples per class
            n_query: Number of query examples per class
            
        Returns:
            Dictionary with train/val/test splits
        """
        # Group contracts by vulnerability type
        vuln_groups = {}
        for contract in contracts:
            vuln_type = contract.get('vulnerability_type', 'Unknown')
            if vuln_type not in vuln_groups:
                vuln_groups[vuln_type] = []
            vuln_groups[vuln_type].append(contract)
        
        # Filter out classes with insufficient samples
        min_samples = k_shot + n_query + 5  # +5 for safety margin
        valid_classes = {
            vuln_type: contracts_list 
            for vuln_type, contracts_list in vuln_groups.items() 
            if len(contracts_list) >= min_samples
        }
        
        logger.info(f"Found {len(valid_classes)} valid classes with sufficient samples")
        for vuln_type, contracts_list in valid_classes.items():
            logger.info(f"  {vuln_type}: {len(contracts_list)} samples")
        
        # Split each class into train/val/test
        train_data = []
        val_data = []
        test_data = []
        
        for vuln_type, contracts_list in valid_classes.items():
            # Shuffle contracts
            np.random.shuffle(contracts_list)
            
            # 60% train, 20% val, 20% test
            n_total = len(contracts_list)
            n_train = int(0.6 * n_total)
            n_val = int(0.2 * n_total)
            
            train_data.extend(contracts_list[:n_train])
            val_data.extend(contracts_list[n_train:n_train + n_val])
            test_data.extend(contracts_list[n_train + n_val:])
        
        return {
            'train': train_data,
            'val': val_data,
            'test': test_data,
            'n_classes': len(valid_classes),
            'class_names': list(valid_classes.keys()),
            'class_distribution': {
                vuln_type: len(contracts_list) 
                for vuln_type, contracts_list in valid_classes.items()
            }
        }
    
    def save_processed_data(self, data: Dict[str, Any], filename: str):
        """
        Save processed data to disk
        
        Args:
            data: Data dictionary to save
            filename: Output filename
        """
        # Create processed directory if it doesn't exist
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        output_path = self.processed_dir / filename
        
        # Save as JSON
        if filename.endswith('.json'):
            with open(output_path, 'w') as f:
                json.dump(data, f, indent=2)
        # Save as pickle for complex objects
        elif filename.endswith('.pkl'):
            import pickle
            with open(output_path, 'wb') as f:
                pickle.dump(data, f)
        # Save as PyTorch tensor
        elif filename.endswith('.pt'):
            torch.save(data, output_path)
        
        logger.info(f"Saved processed data to {output_path}")
    
    def load_processed_data(self, filename: str) -> Any:
        """
        Load processed data from disk
        
        Args:
            filename: Input filename
            
        Returns:
            Loaded data
        """
        input_path = self.processed_dir / filename
        
        if not input_path.exists():
            raise FileNotFoundError(f"Processed data file not found: {input_path}")
        
        # Load based on extension
        if filename.endswith('.json'):
            with open(input_path, 'r') as f:
                data = json.load(f)
        elif filename.endswith('.pkl'):
            import pickle
            with open(input_path, 'rb') as f:
                data = pickle.load(f)
        elif filename.endswith('.pt'):
            data = torch.load(input_path)
        else:
            raise ValueError(f"Unsupported file format: {filename}")
        
        logger.info(f"Loaded processed data from {input_path}")
        return data
    
    def get_data_statistics(self, contracts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Compute statistics about the dataset
        
        Args:
            contracts: List of contract dictionaries
            
        Returns:
            Statistics dictionary
        """
        if not contracts:
            return {}
        
        # Count by vulnerability type
        vuln_counts = {}
        for contract in contracts:
            vuln_type = contract.get('vulnerability_type', 'Unknown')
            vuln_counts[vuln_type] = vuln_counts.get(vuln_type, 0) + 1
        
        # Code length statistics
        code_lengths = [len(contract['code']) for contract in contracts]
        
        stats = {
            'total_contracts': len(contracts),
            'vulnerability_distribution': vuln_counts,
            'n_classes': len(vuln_counts),
            'code_length': {
                'mean': np.mean(code_lengths),
                'std': np.std(code_lengths),
                'min': np.min(code_lengths),
                'max': np.max(code_lengths),
                'median': np.median(code_lengths)
            }
        }
        
        return stats


# Helper functions for training/testing scripts

def load_dataset(data_dir: str, split: str = 'train') -> List[Dict[str, Any]]:
    """
    Load dataset for a specific split
    
    Args:
        data_dir: Root data directory
        split: Data split ('train', 'val', 'test')
        
    Returns:
        List of contract dictionaries
    """
    loader = VulnerabilityDataLoader(data_dir)
    split_dir = Path(data_dir) / split
    
    if not split_dir.exists():
        logger.warning(f"Split directory not found: {split_dir}")
        # Try loading from data_dir directly
        contracts = loader.load_labeled_contracts(data_dir)
    else:
        contracts = loader.load_labeled_contracts(split_dir)
    
    logger.info(f"Loaded {len(contracts)} contracts for split '{split}'")
    return contracts


def prepare_few_shot_dataset(contracts: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """
    Organize contracts by vulnerability class for few-shot sampling
    
    Args:
        contracts: List of contract dictionaries
        
    Returns:
        Dictionary mapping class names to lists of contracts
    """
    dataset_by_class = {}
    
    for contract in contracts:
        vuln_type = contract.get('vulnerability_type', 'unknown')
        
        if vuln_type not in dataset_by_class:
            dataset_by_class[vuln_type] = []
        
        dataset_by_class[vuln_type].append(contract)
    
    logger.info(f"Organized {len(contracts)} contracts into {len(dataset_by_class)} classes")
    for class_name, samples in dataset_by_class.items():
        logger.info(f"  {class_name}: {len(samples)} samples")
    
    return dataset_by_class

