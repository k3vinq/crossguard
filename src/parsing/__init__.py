"""
Parsing module for Solidity contracts
Provides adapters for various parsing backends
"""

from src.parsing.slither_adapter import SlitherAdapter, SolidityParser

__all__ = ['SlitherAdapter', 'SolidityParser']
