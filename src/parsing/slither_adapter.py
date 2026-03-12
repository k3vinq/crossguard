"""
Solidity Parsing Adapter
Provides unified interface for parsing Solidity contracts using Slither
"""

import logging
from typing import Dict, List, Any, Optional
from pathlib import Path
import tempfile
import os

logger = logging.getLogger(__name__)

try:
    from slither import Slither
    from slither.core.declarations import Contract, Function, Modifier
    from slither.core.variables.state_variable import StateVariable
    SLITHER_AVAILABLE = True
except ImportError:
    logger.warning("Slither not available. Install with: pip install slither-analyzer")
    SLITHER_AVAILABLE = False


class SlitherAdapter:
    """
    Adapter for Slither static analysis framework
    Provides clean interface for CPG construction
    """
    
    def __init__(self, solc_version: Optional[str] = None):
        """
        Initialize Slither adapter
        
        Args:
            solc_version: Specific solc version to use (e.g., "0.8.0")
        """
        if not SLITHER_AVAILABLE:
            raise ImportError("Slither is not installed. Install with: pip install slither-analyzer")
        
        self.solc_version = solc_version
        
    def parse_contract(self, code: str, contract_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Parse a Solidity contract using Slither
        
        Args:
            code: Solidity source code
            contract_name: Optional contract name for caching
            
        Returns:
            Dictionary with parsed information
        """
        # Write code to temporary file (Slither needs file path)
        with tempfile.NamedTemporaryFile(mode='w', suffix='.sol', delete=False) as f:
            f.write(code)
            temp_path = f.name
        
        try:
            # Run Slither analysis
            slither = Slither(temp_path, solc=self.solc_version)
            
            # Extract information from all contracts in file
            contracts_info = []
            for contract in slither.contracts:
                info = self._extract_contract_info(contract)
                contracts_info.append(info)
            
            result = {
                'contracts': contracts_info,
                'compilation_unit': {
                    'solc_version': slither.crytic_compile.compiler_version,
                    'source_units': list(slither.source_units.keys())
                }
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Slither parsing failed: {e}")
            return {'contracts': [], 'error': str(e)}
            
        finally:
            # Cleanup temp file
            try:
                os.unlink(temp_path)
            except:
                pass
    
    def _extract_contract_info(self, contract: 'Contract') -> Dict[str, Any]:
        """Extract detailed information from a Slither contract"""
        
        info = {
            'name': contract.name,
            'kind': contract.contract_kind,  # contract, interface, library
            'is_interface': contract.is_interface,
            'is_library': contract.is_library,
            'inheritance': [c.name for c in contract.inheritance],
            'functions': self._extract_functions(contract),
            'modifiers': self._extract_modifiers(contract),
            'state_variables': self._extract_state_variables(contract),
            'events': self._extract_events(contract),
            'using_for': self._extract_using_for(contract),
        }
        
        return info
    
    def _extract_functions(self, contract: 'Contract') -> List[Dict[str, Any]]:
        """Extract function information"""
        functions = []
        
        for func in contract.functions:
            func_info = {
                'name': func.name,
                'full_name': func.full_name,
                'signature': func.signature_str,
                'visibility': func.visibility,
                'view': func.view,
                'pure': func.pure,
                'payable': func.payable,
                'is_constructor': func.is_constructor,
                'is_fallback': func.is_fallback,
                'is_receive': func.is_receive,
                'modifiers': [m.name for m in func.modifiers],
                'parameters': [(p.name, str(p.type)) for p in func.parameters],
                'returns': [(r.name, str(r.type)) for r in func.returns],
                'state_variables_read': [v.name for v in func.state_variables_read],
                'state_variables_written': [v.name for v in func.state_variables_written],
                'internal_calls': [str(c) for c in func.internal_calls],
                'external_calls': [str(c) for c in func.high_level_calls],
                'low_level_calls': func.low_level_calls,
                'requires': self._extract_requires(func),
                'has_assembly': len(func.inline_assembly_nodes) > 0,
            }
            
            # Control flow
            if func.entry_point:
                func_info['cfg_nodes'] = len(func.nodes)
                func_info['has_loops'] = func.contains_loops
                func_info['has_assembly'] = len(func.inline_assembly_nodes) > 0
            
            functions.append(func_info)
        
        return functions
    
    def _extract_modifiers(self, contract: 'Contract') -> List[Dict[str, Any]]:
        """Extract modifier information"""
        modifiers = []
        
        for mod in contract.modifiers:
            mod_info = {
                'name': mod.name,
                'parameters': [(p.name, str(p.type)) for p in mod.parameters],
                'state_variables_read': [v.name for v in mod.state_variables_read],
                'requires': self._extract_requires(mod),
            }
            modifiers.append(mod_info)
        
        return modifiers
    
    def _extract_state_variables(self, contract: 'Contract') -> List[Dict[str, Any]]:
        """Extract state variable information"""
        variables = []
        
        for var in contract.state_variables:
            var_info = {
                'name': var.name,
                'type': str(var.type),
                'visibility': var.visibility,
                'is_constant': var.is_constant,
                'is_immutable': var.is_immutable,
                'initialized': var.initialized,
            }
            variables.append(var_info)
        
        return variables
    
    def _extract_events(self, contract: 'Contract') -> List[Dict[str, Any]]:
        """Extract event information"""
        events = []
        
        for event in contract.events:
            event_info = {
                'name': event.name,
                'parameters': [(p.name, str(p.type), p.indexed) for p in event.elems],
            }
            events.append(event_info)
        
        return events
    
    def _extract_using_for(self, contract: 'Contract') -> List[Dict[str, str]]:
        """Extract using-for directives"""
        using_for = []
        
        for directive in contract.using_for:
            using_for.append({
                'library': str(directive),
                'type': 'any'  # Simplified
            })
        
        return using_for
    
    def _extract_requires(self, func_or_mod) -> List[str]:
        """Extract require statements from function or modifier"""
        requires = []
        
        try:
            for node in func_or_mod.nodes:
                if node.contains_require_or_assert():
                    # Get the condition expression
                    for ir in node.irs:
                        if hasattr(ir, 'condition'):
                            requires.append(str(ir.condition))
        except:
            pass
        
        return requires


class SolidityParser:
    """
    High-level Solidity parser interface
    Abstracts away specific parsing backend
    """
    
    def __init__(self, backend: str = "slither"):
        """
        Initialize parser
        
        Args:
            backend: Parsing backend ("slither" or fallback to "regex")
        """
        self.backend = backend
        
        if backend == "slither" and SLITHER_AVAILABLE:
            self.adapter = SlitherAdapter()
        else:
            logger.warning("Slither not available, falling back to limited parsing")
            self.adapter = None
    
    def parse(self, code: str) -> Dict[str, Any]:
        """
        Parse Solidity code
        
        Args:
            code: Solidity source code
            
        Returns:
            Parsed contract information
        """
        if self.adapter:
            return self.adapter.parse_contract(code)
        else:
            # Fallback: return minimal structure
            logger.warning("Using fallback parser - limited functionality")
            return {
                'contracts': [{
                    'name': 'UnknownContract',
                    'functions': [],
                    'state_variables': [],
                }],
                'error': 'Slither not available'
            }
