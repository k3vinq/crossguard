from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Set
import networkx as nx


class NodeType(Enum):
    CONTRACT = "CONTRACT"
    
    FUNCTION = "FUNCTION"
    MODIFIER = "MODIFIER"
    EVENT = "EVENT"
    
    VARIABLE_STATE = "VARIABLE_STATE"
    VARIABLE_LOCAL = "VARIABLE_LOCAL"
    PARAMETER = "PARAMETER"
    
    CALL = "CALL"
    EXTERNAL_CALL = "EXTERNAL_CALL"
    ASSIGNMENT = "ASSIGNMENT"
    
    REQUIRE_ASSERT = "REQUIRE_ASSERT"
    IF = "IF"
    LOOP = "LOOP"
    RETURN = "RETURN"
    
    LITERAL = "LITERAL"
    TYPE_CAST = "TYPE_CAST"
    INLINE_ASSEMBLY = "INLINE_ASSEMBLY"
    
    MINT = "MINT"
    BURN = "BURN"
    TRANSFER = "TRANSFER"
    UNLOCK = "UNLOCK"
    VALIDATOR_UPDATE = "VALIDATOR_UPDATE"
    BRIDGE_ENDPOINT_UPDATE = "BRIDGE_ENDPOINT_UPDATE"
    PAUSE_OPERATION = "PAUSE_OPERATION"
    UPGRADE_OPERATION = "UPGRADE_OPERATION"


class EdgeType(Enum):
    AST_CHILD = "AST_CHILD"
    
    CFG_NEXT = "CFG_NEXT"
    CFG_BRANCH_TRUE = "CFG_BRANCH_TRUE"
    CFG_BRANCH_FALSE = "CFG_BRANCH_FALSE"
    
    DFG_USE_DEF = "DFG_USE_DEF"
    
    CALLS = "CALLS"
    CALLS_INTERNAL = "CALLS_INTERNAL"
    CALLS_EXTERNAL = "CALLS_EXTERNAL"
    
    READS = "READS"
    WRITES = "WRITES"
    
    GUARDED_BY = "GUARDED_BY"
    MODIFIED_BY = "MODIFIED_BY"
    
    INHERITS = "INHERITS"
    
    DOMINATES = "DOMINATES"
    POST_DOMINATES = "POST_DOMINATES"
    
    REACHES_SENSITIVE_SINK = "REACHES_SENSITIVE_SINK"
    VERIFIES = "VERIFIES"
    AUTHORIZES = "AUTHORIZES"
    PROTECTS = "PROTECTS"


@dataclass
class CPGNode:
    node_id: str
    node_type: NodeType
    attributes: Dict[str, Any] = field(default_factory=dict)
    
    name: Optional[str] = None
    line_number: Optional[int] = None
    source_location: Optional[str] = None
    
    is_sensitive_sink: bool = False
    sensitivity_level: str = "none"
    requires_verification: bool = False
    requires_authorization: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'node_id': self.node_id,
            'node_type': self.node_type.value,
            'name': self.name,
            'line_number': self.line_number,
            'source_location': self.source_location,
            'is_sensitive_sink': self.is_sensitive_sink,
            'sensitivity_level': self.sensitivity_level,
            'attributes': self.attributes,
        }


@dataclass
class CPGEdge:
    source_id: str
    target_id: str
    edge_type: EdgeType
    attributes: Dict[str, Any] = field(default_factory=dict)
    
    condition: Optional[str] = None
    probability: Optional[float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'source_id': self.source_id,
            'target_id': self.target_id,
            'edge_type': self.edge_type.value,
            'condition': self.condition,
            'attributes': self.attributes,
        }


class CPGSchema:
    
    @staticmethod
    def get_valid_edge_types_for_node(node_type: NodeType) -> Set[EdgeType]:
        edge_rules = {
            NodeType.CONTRACT: {
                EdgeType.AST_CHILD,
                EdgeType.INHERITS,
            },
            NodeType.FUNCTION: {
                EdgeType.AST_CHILD,
                EdgeType.CFG_NEXT,
                EdgeType.CALLS,
                EdgeType.CALLS_INTERNAL,
                EdgeType.CALLS_EXTERNAL,
                EdgeType.READS,
                EdgeType.WRITES,
                EdgeType.MODIFIED_BY,
                EdgeType.REACHES_SENSITIVE_SINK,
            },
            NodeType.MODIFIER: {
                EdgeType.AST_CHILD,
                EdgeType.PROTECTS,
                EdgeType.VERIFIES,
                EdgeType.AUTHORIZES,
            },
            NodeType.REQUIRE_ASSERT: {
                EdgeType.VERIFIES,
                EdgeType.AUTHORIZES,
                EdgeType.PROTECTS,
            },
            NodeType.EXTERNAL_CALL: {
                EdgeType.CALLS_EXTERNAL,
                EdgeType.REACHES_SENSITIVE_SINK,
            },
            NodeType.ASSIGNMENT: {
                EdgeType.WRITES,
                EdgeType.READS,
                EdgeType.DFG_USE_DEF,
            },
        }
        
        return edge_rules.get(node_type, set())
    
    @staticmethod
    def is_sensitive_operation(node_type: NodeType) -> bool:
        sensitive_types = {
            NodeType.MINT,
            NodeType.BURN,
            NodeType.TRANSFER,
            NodeType.UNLOCK,
            NodeType.VALIDATOR_UPDATE,
            NodeType.BRIDGE_ENDPOINT_UPDATE,
            NodeType.PAUSE_OPERATION,
            NodeType.UPGRADE_OPERATION,
        }
        return node_type in sensitive_types
    
    @staticmethod
    def is_verification_node(node_type: NodeType) -> bool:
        return node_type in {NodeType.REQUIRE_ASSERT, NodeType.MODIFIER}
    
    @staticmethod
    def get_sensitivity_keywords() -> Dict[str, str]:
        return {
            'mint': 'critical',
            'burn': 'critical',
            'setValidator': 'critical',
            'updateBridge': 'critical',
            'upgrade': 'critical',
            'selfDestruct': 'critical',
            
            'transfer': 'high',
            'transferFrom': 'high',
            'unlock': 'high',
            'release': 'high',
            'withdraw': 'high',
            
            'pause': 'medium',
            'unpause': 'medium',
            'lock': 'medium',
            'deposit': 'medium',
            
            'approve': 'low',
            'allowance': 'low',
        }


class CodePropertyGraph:
    
    def __init__(self):
        self.graph = nx.MultiDiGraph()
        self._node_index: Dict[str, CPGNode] = {}
        self._edge_index: List[CPGEdge] = []
        self._contract_name: Optional[str] = None
    
    def add_node(self, node: CPGNode) -> None:
        self.graph.add_node(
            node.node_id,
            node_type=node.node_type,
            **node.to_dict()
        )
        self._node_index[node.node_id] = node
    
    def add_edge(self, edge: CPGEdge) -> None:
        self.graph.add_edge(
            edge.source_id,
            edge.target_id,
            edge_type=edge.edge_type,
            **edge.to_dict()
        )
        self._edge_index.append(edge)
    
    def get_node(self, node_id: str) -> Optional[CPGNode]:
        return self._node_index.get(node_id)
    
    def get_nodes_by_type(self, node_type: NodeType) -> List[CPGNode]:
        return [
            node for node in self._node_index.values()
            if node.node_type == node_type
        ]
    
    def get_sensitive_sinks(self) -> List[CPGNode]:
        return [
            node for node in self._node_index.values()
            if node.is_sensitive_sink
        ]
    
    def get_edges_by_type(self, edge_type: EdgeType) -> List[CPGEdge]:
        return [
            edge for edge in self._edge_index
            if edge.edge_type == edge_type
        ]
    
    def get_successors(self, node_id: str, edge_type: Optional[EdgeType] = None) -> List[str]:
        if edge_type:
            return [
                succ for succ in self.graph.successors(node_id)
                if any(
                    self.graph.edges[node_id, succ, key].get('edge_type') == edge_type
                    for key in self.graph[node_id][succ]
                )
            ]
        return list(self.graph.successors(node_id))
    
    def get_predecessors(self, node_id: str, edge_type: Optional[EdgeType] = None) -> List[str]:
        if edge_type:
            return [
                pred for pred in self.graph.predecessors(node_id)
                if any(
                    self.graph.edges[pred, node_id, key].get('edge_type') == edge_type
                    for key in self.graph[pred][node_id]
                )
            ]
        return list(self.graph.predecessors(node_id))
    
    def find_paths(self, source_id: str, target_id: str, max_length: int = 10) -> List[List[str]]:
        try:
            return list(nx.all_simple_paths(
                self.graph, source_id, target_id, cutoff=max_length
            ))
        except nx.NetworkXNoPath:
            return []
    
    def get_statistics(self) -> Dict[str, Any]:
        node_type_counts = {}
        for node in self._node_index.values():
            node_type_counts[node.node_type.value] = node_type_counts.get(node.node_type.value, 0) + 1
        
        edge_type_counts = {}
        for edge in self._edge_index:
            edge_type_counts[edge.edge_type.value] = edge_type_counts.get(edge.edge_type.value, 0) + 1
        
        return {
            'num_nodes': len(self._node_index),
            'num_edges': len(self._edge_index),
            'node_type_counts': node_type_counts,
            'edge_type_counts': edge_type_counts,
            'num_sensitive_sinks': len(self.get_sensitive_sinks()),
            'contract_name': self._contract_name,
        }
    
    def to_networkx(self) -> nx.MultiDiGraph:
        return self.graph
