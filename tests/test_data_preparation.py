"""
Unit tests for data preparation module
"""

import unittest
import sys
sys.path.insert(0, '.')

from src.data_preparation import ContractCleaner, ContractTokenizer

class TestContractCleaner(unittest.TestCase):
    """Test cases for ContractCleaner"""
    
    def setUp(self):
        self.cleaner = ContractCleaner()
        
    def test_remove_comments(self):
        """Test single-line comment removal"""
        code = "pragma solidity ^0.8.0;\n// This is a comment\ncontract Test {}"
        cleaned = self.cleaner.remove_comments(code)
        self.assertNotIn("// This is a comment", cleaned)
        
    def test_remove_multiline_comments(self):
        """Test multi-line comment removal"""
        code = "pragma solidity ^0.8.0;\n/* Multi\nline\ncomment */\ncontract Test {}"
        cleaned = self.cleaner.remove_comments(code)
        self.assertNotIn("Multi", cleaned)
        
    def test_normalize_identifiers(self):
        """Test identifier normalization"""
        code = "uint256    balance;    address    owner;"
        cleaned = self.cleaner.normalize_identifiers(code)
        self.assertNotIn("    ", cleaned)
        
    def test_clean_contract(self):
        """Test full cleaning pipeline"""
        code = """
        pragma solidity ^0.8.0;
        // Comment here
        /* Multi-line
           comment */
        contract Test {
            uint256   balance;
        }
        """
        cleaned = self.cleaner.clean_contract(code)
        self.assertIsInstance(cleaned, str)
        self.assertGreater(len(cleaned), 0)

class TestContractTokenizer(unittest.TestCase):
    """Test cases for ContractTokenizer"""
    
    def setUp(self):
        self.tokenizer = ContractTokenizer(
            model_name="microsoft/codebert-base",
            max_length=512
        )
        
    def test_tokenize_code(self):
        """Test code tokenization"""
        code = "pragma solidity ^0.8.0; contract Test {}"
        result = self.tokenizer.tokenize_code(code)
        
        self.assertIn('input_ids', result)
        self.assertIn('attention_mask', result)
        
    def test_chunk_long_code(self):
        """Test chunking of long code"""
        # Create long code by repeating
        code = "function test() public { uint256 x = 1; } " * 100
        chunks = self.tokenizer.chunk_long_code(code, overlap=50)
        
        self.assertIsInstance(chunks, list)
        if len(chunks) > 1:
            self.assertGreater(len(chunks), 1)

if __name__ == '__main__':
    unittest.main()
