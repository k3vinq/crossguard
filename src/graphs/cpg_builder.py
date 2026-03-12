"""
CPG Builder
Constructs Code Property Graph from Slither analysis results
"""

import logging
from typing import Dict, List, Any, Optional, Set
from pathlib import Path
import hashlib

from src.graphs.cpg_schema import (
    CodePropertyGraph, CPGNode, CPGEdge,
    NodeType, EdgeType, CPGSchema
)
from src.parsing.slither_adapter import SlitherAdapter

logger = logging.getLogger(__name__)


class CPGBuilder:
    """
    Builds Code Property Graph from parsed Solidity contracts
    """
    
    def __init__(self):
        self.parser = SlitherAdapter()
        self.schema = CPGSchema()
        self._node_counter = 0
    
    def build_from_code(self, code: str, contract_name: Optional[str] = None) -> CodePropertyGraph:
        """
        Build CPG from Solidity source code
        
        Args:
            code: Solidity source code
            contract_name: Optional contract name
            
        Returns:
            Constructed Code Property Graph
        """
        # Parse with Slither
        parsed = self.parser.parse_contract(code, contract_name)
        
        if 'error' in parsed and not parsed['contracts']:
            logger.error(f"Failed to parse contract: {parsed.get('error')}")
            # Return empty CPG
            return CodePropertyGraph()
        
        # Build CPG from parsed data
        cpg = CodePropertyGraph()
        
        # Process each contract
        for contract_info in parsed['contracts']:
            self._build_contract_cpg(cpg, contract_info)
        
        # Add security annotations
        self._annotate_sensitive_operations(cpg)
        self._annotate_verification_relations(cpg)
        
        logger.info(f"Built CPG with {len(cpg._node_index)} nodes and {len(cpg._edge_index)} edges")
        
        return cpg
    
    def _build_contract_cpg(self, cpg: CodePropertyGraph, contract_info: Dict[str, Any]) -> None:
        """Build CPG for a single contract"""
        contract_name = contract_info['name']
        cpg._contract_name = contract_name
        
        # Add contract node
        contract_node = CPGNode(
            node_id=f"contract_{contract_name}",
            node_type=NodeType.CONTRACT,
            name=contract_name,
            attributes={
                'kind': contract_info.get('kind', 'contract'),
                'is_interface': contract_info.get('is_interface', False),
                'is_library': contract_info.get('is_library', False),
            }
        )
        cpg.add_node(contract_node)
        
        # Process inheritance
        for parent_name in contract_info.get('inheritance', []):
            parent_node_id = f"contract_{parent_name}"
            if parent_node_id not in cpg._node_index:
                parent_node = CPGNode(
                    node_id=parent_node_id,
                    node_type=NodeType.CONTRACT,
                    name=parent_name
                )
                cpg.add_node(parent_node)
            
            cpg.add_edge(CPGEdge(
                source_id=contract_node.node_id,
                target_id=parent_node_id,
                edge_type=EdgeType.INHERITS
            ))
        
        # Process state variables
        for var_info in contract_info.get('state_variables', []):
            self._add_state_variable(cpg, contract_node.node_id, var_info)
        
        # Process functions
        for func_info in contract_info.get('functions', []):
            self._add_function(cpg, contract_node.node_id, func_info)
        
        # Process modifiers
        for mod_info in contract_info.get('modifiers', []):
            self._add_modifier(cpg, contract_node.node_id, mod_info)
        
        # Process events
        for event_info in contract_info.get('events', []):
            self._add_event(cpg, contract_node.node_id, event_info)
    
    def _add_state_variable(self, cpg: CodePropertyGraph, contract_id: str, var_info: Dict[str, Any]) -> str:
        """Add state variable node"""
        var_id = self._generate_id('var', var_info['name'])
        
        node = CPGNode(
            node_id=var_id,
            node_type=NodeType.VARIABLE_STATE,
            name=var_info['name'],
            attributes={
                'type': var_info['type'],
                'visibility': var_info.get('visibility', 'internal'),
                'is_constant': var_info.get('is_constant', False),
                'is_immutable': var_info.get('is_immutable', False),
            }
        )
        cpg.add_node(node)
        
        # Link to contract
        cpg.add_edge(CPGEdge(
            source_id=contract_id,
            target_id=var_id,
            edge_type=EdgeType.AST_CHILD
        ))
        
        return var_id
    
    def _add_function(self, cpg: CodePropertyGraph, contract_id: str, func_info: Dict[str, Any]) -> str:
        """Add function node and its internal structure"""
        func_id = self._generate_id('func', func_info['name'])
        
        # Determine if function is sensitive
        func_name_lower = func_info['name'].lower()
        sensitivity = self._determine_sensitivity(func_name_lower)
        
        node = CPGNode(
            node_id=func_id,
            node_type=NodeType.FUNCTION,
            name=func_info['name'],
            attributes={
                'signature': func_info.get('signature', ''),
                'visibility': func_info.get('visibility', 'public'),
                'view': func_info.get('view', False),
                'pure': func_info.get('pure', False),
                'payable': func_info.get('payable', False),
                'is_constructor': func_info.get('is_constructor', False),
                'modifiers': func_info.get('modifiers', []),
            },
            sensitivity_level=sensitivity,
            is_sensitive_sink=sensitivity in ['high', 'critical']
        )
        cpg.add_node(node)
        
        # Link to contract
        cpg.add_edge(CPGEdge(
            source_id=contract_id,
            target_id=func_id,
            edge_type=EdgeType.AST_CHILD
        ))
        
        # Add parameters
        for param_name, param_type in func_info.get('parameters', []):
            param_id = self._generate_id('param', f"{func_info['name']}_{param_name}")
            param_node = CPGNode(
                node_id=param_id,
                node_type=NodeType.PARAMETER,
                name=param_name,
                attributes={'type': param_type}
            )
            cpg.add_node(param_node)
            cpg.add_edge(CPGEdge(
                source_id=func_id,
                target_id=param_id,
                edge_type=EdgeType.AST_CHILD
            ))
        
        # Add require/assert statements
        for require_cond in func_info.get('requires', []):
            req_id = self._generate_id('require')
            req_node = CPGNode(
                node_id=req_id,
                node_type=NodeType.REQUIRE_ASSERT,
                attributes={'condition': require_cond}
            )
            cpg.add_node(req_node)
            cpg.add_edge(CPGEdge(
                source_id=func_id,
                target_id=req_id,
                edge_type=EdgeType.AST_CHILD
            ))
        
        # Add state variable reads
        for var_name in func_info.get('state_variables_read', []):
            var_id = self._find_or_create_var(cpg, contract_id, var_name)
            cpg.add_edge(CPGEdge(
                source_id=func_id,
                target_id=var_id,
                edge_type=EdgeType.READS
            ))
        
        # Add state variable writes
        for var_name in func_info.get('state_variables_written', []):
            var_id = self._find_or_create_var(cpg, contract_id, var_name)
            cpg.add_edge(CPGEdge(
                source_id=func_id,
                target_id=var_id,
                edge_type=EdgeType.WRITES
            ))
        
        # Add internal calls
        for call_target in func_info.get('internal_calls', []):
            call_id = self._generate_id('call')
            call_node = CPGNode(
                node_id=call_id,
                node_type=NodeType.CALL,
                attributes={'target': str(call_target)}
            )
            cpg.add_node(call_node)
            cpg.add_edge(CPGEdge(
                source_id=func_id,
                target_id=call_id,
                edge_type=EdgeType.CALLS_INTERNAL
            ))
        
        # Add external calls
        for call_info in func_info.get('external_calls', []):
            call_id = self._generate_id('ext_call')
            call_node = CPGNode(
                node_id=call_id,
                node_type=NodeType.EXTERNAL_CALL,
                attributes={'target': str(call_info)}
            )
            cpg.add_node(call_node)
            cpg.add_edge(CPGEdge(
                source_id=func_id,
                target_id=call_id,
                edge_type=EdgeType.CALLS_EXTERNAL
            ))
        
        # Link modifiers
        for mod_name in func_info.get('modifiers', []):
            mod_id = f"mod_{mod_name}"
            # Modifier might not exist yet, will be linked later
            cpg.add_edge(CPGEdge(
                source_id=func_id,
                target_id=mod_id,
                edge_type=EdgeType.MODIFIED_BY
            ))
        
        return func_id
    
    def _add_modifier(self, cpg: CodePropertyGraph, contract_id: str, mod_info: Dict[str, Any]) -> str:
        """Add modifier node"""
        mod_id = f"mod_{mod_info['name']}"
        
        node = CPGNode(
            node_id=mod_id,
            node_type=NodeType.MODIFIER,
            name=mod_info['name'],
            attributes={
                'parameters': mod_info.get('parameters', []),
            }
        )
        cpg.add_node(node)
        
        # Link to contract
        cpg.add_edge(CPGEdge(
            source_id=contract_id,
            target_id=mod_id,
            edge_type=EdgeType.AST_CHILD
        ))
        
        # Add require statements
        for require_cond in mod_info.get('requires', []):
            req_id = self._generate_id('require')
            req_node = CPGNode(
                node_id=req_id,
                node_type=NodeType.REQUIRE_ASSERT,
                attributes={'condition': require_cond}
            )
            cpg.add_node(req_node)
            cpg.add_edge(CPGEdge(
                source_id=mod_id,
                target_id=req_id,
                edge_type=EdgeType.AST_CHILD
            ))
        
        return mod_id
    
    def _add_event(self, cpg: CodePropertyGraph, contract_id: str, event_info: Dict[str, Any]) -> str:
        """Add event node"""
        event_id = self._generate_id('event', event_info['name'])
        
        node = CPGNode(
            node_id=event_id,
            node_type=NodeType.EVENT,
            name=event_info['name'],
            attributes={
                'parameters': event_info.get('parameters', []),
            }
        )
        cpg.add_node(node)
        
        # Link to contract
        cpg.add_edge(CPGEdge(
            source_id=contract_id,
            target_id=event_id,
            edge_type=EdgeType.AST_CHILD
        ))
        
        return event_id
    
    def _annotate_sensitive_operations(self, cpg: CodePropertyGraph) -> None:
        """Annotate nodes that represent sensitive operations"""
        sensitivity_keywords = self.schema.get_sensitivity_keywords()
        
        for node in cpg._node_index.values():
            if node.node_type == NodeType.FUNCTION and node.name:
                name_lower = node.name.lower()
                for keyword, level in sensitivity_keywords.items():
                    if keyword.lower() in name_lower:
                        node.sensitivity_level = level
                        if level in ['high', 'critical']:
                            node.is_sensitive_sink = True
                        break
    
    def _annotate_verification_relations(self, cpg: CodePropertyGraph) -> None:
        """
        Annotate verification relations between guards and sensitive operations
        """
        # Find all require/assert nodes
        verification_nodes = cpg.get_nodes_by_type(NodeType.REQUIRE_ASSERT)
        
        # Find all sensitive sinks
        sensitive_nodes = cpg.get_sensitive_sinks()
        
        # For each sensitive operation, check if it's protected by verification
        for sink_node in sensitive_nodes:
            # Find functions containing this sink
            for func_node in cpg.get_nodes_by_type(NodeType.FUNCTION):
                # Check if function contains verification nodes
                func_verifications = [
                    v for v in verification_nodes
                    if v.node_id in cpg.get_successors(func_node.node_id, EdgeType.AST_CHILD)
                ]
                
                if func_verifications:
                    # Add verification edges
                    for ver_node in func_verifications:
                        cpg.add_edge(CPGEdge(
                            source_id=ver_node.node_id,
                            target_id=sink_node.node_id,
                            edge_type=EdgeType.PROTECTS
                        ))
                else:
                    # Mark as unprotected sensitive operation
                    sink_node.requires_verification = True
    
    def _find_or_create_var(self, cpg: CodePropertyGraph, contract_id: str, var_name: str) -> str:
        """Find existing state variable or create placeholder"""
        var_id = f"var_{var_name}"
        
        if var_id not in cpg._node_index:
            # Create placeholder
            node = CPGNode(
                node_id=var_id,
                node_type=NodeType.VARIABLE_STATE,
                name=var_name,
                attributes={'placeholder': True}
            )
            cpg.add_node(node)
            cpg.add_edge(CPGEdge(
                source_id=contract_id,
                target_id=var_id,
                edge_type=EdgeType.AST_CHILD
            ))
        
        return var_id
    
    def _determine_sensitivity(self, function_name: str) -> str:
        """Determine sensitivity level from function name"""
        sensitivity_keywords = self.schema.get_sensitivity_keywords()
        
        for keyword, level in sensitivity_keywords.items():
            if keyword.lower() in function_name:
                return level
        
        return 'none'
    
    def _generate_id(self, prefix: str, suffix: str = '') -> str:
        """Generate unique node ID"""
        self._node_counter += 1
        if suffix:
            return f"{prefix}_{suffix}_{self._node_counter}"
        return f"{prefix}_{self._node_counter}"
