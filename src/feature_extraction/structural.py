"""
Structural feature extraction module for CrossGuard
Extracts features using Code Property Graphs (CPG) and Graph Neural Networks
"""

import logging
import torch
import torch.nn as nn
import networkx as nx
from typing import Dict, List, Any, Tuple
import numpy as np
import re

logger = logging.getLogger(__name__)

class CodePropertyGraph:
    """
    Builds Code Property Graphs from Solidity contracts
    """
    
    def __init__(self):
        self.node_types = [
            'FUNCTION', 'VARIABLE', 'CALL', 'ASSIGNMENT', 
            'CONDITION', 'LOOP', 'CONTRACT', 'MODIFIER'
        ]
        
    def extract_ast_nodes(self, code: str) -> List[Dict[str, Any]]:
        """
        Extract AST-like nodes from Solidity code using a lightweight,
        regex-and-brace-scanning approach.

        Note: This is not a full parser. For robust CPG construction use
        a Solidity parser such as solidity-parser (JS) or tree-sitter with the
        solidity grammar. This implementation improves on the placeholder by
        extracting contracts, functions, modifiers, variable declarations,
        control statements and function calls with approximate source spans.
        """
        nodes: List[Dict[str, Any]] = []

        def find_matching_brace(text: str, start: int) -> int:
            """Find index of matching closing brace starting from an opening brace at start."""
            assert text[start] == '{'
            depth = 0
            for i in range(start, len(text)):
                if text[i] == '{':
                    depth += 1
                elif text[i] == '}':
                    depth -= 1
                    if depth == 0:
                        return i
            return len(text) - 1

        lowered = code.lower()

        # 1) Extract contract blocks
        for match in re.finditer(r'contract\s+(\w+)', code):
            cname = match.group(1)
            # find opening brace after contract name
            open_idx = code.find('{', match.end())
            if open_idx == -1:
                continue
            close_idx = find_matching_brace(code, open_idx)
            body = code[open_idx+1:close_idx]
            nodes.append({
                'type': 'CONTRACT',
                'name': cname,
                'start': match.start(),
                'end': close_idx,
                'code': body
            })

            # Within contract body, extract functions and modifiers
            offset = open_idx + 1
            i = 0
            while True:
                # search for next function or modifier keyword
                fn_match = re.search(r'\b(function|modifier)\s+(\w+)', code[offset:])
                if not fn_match:
                    break
                kw = fn_match.group(1)
                name = fn_match.group(2)
                fn_start = offset + fn_match.start()

                # find the first brace after the function signature
                brace_idx = code.find('{', fn_start)
                if brace_idx == -1:
                    offset = fn_start + len(name)
                    continue
                brace_end = find_matching_brace(code, brace_idx)
                fn_body = code[brace_idx+1:brace_end]

                node_type = 'FUNCTION' if kw == 'function' else 'MODIFIER'
                nodes.append({
                    'type': node_type,
                    'name': name,
                    'start': fn_start,
                    'end': brace_end,
                    'code': fn_body
                })

                offset = brace_end + 1

        # 2) Extract free functions (outside explicit contract) as fallback
        if 'function' in lowered and not any(n for n in nodes if n['type'] == 'FUNCTION'):
            offset = 0
            while True:
                fm = re.search(r'\bfunction\s+(\w+)', code[offset:])
                if not fm:
                    break
                name = fm.group(1)
                fn_start = offset + fm.start()
                brace_idx = code.find('{', fn_start)
                if brace_idx == -1:
                    offset = fn_start + len(name)
                    continue
                brace_end = find_matching_brace(code, brace_idx)
                fn_body = code[brace_idx+1:brace_end]
                nodes.append({
                    'type': 'FUNCTION',
                    'name': name,
                    'start': fn_start,
                    'end': brace_end,
                    'code': fn_body
                })
                offset = brace_end + 1

        # 3) Variable declarations and assignments
        # naive pattern: type name; or type name = ...;
        var_pattern = re.compile(r'\b(mapping|uint\d*|int\d*|address|bool|string|bytes)\s+(\w+)')
        for m in var_pattern.finditer(code):
            varname = m.group(2)
            # avoid duplicating function/contract names
            if any(n for n in nodes if n.get('name') == varname):
                continue
            nodes.append({
                'type': 'VARIABLE',
                'name': varname,
                'start': m.start(),
                'end': m.end(),
                'code': code[m.start():m.end()]
            })

        # 4) Control structures and conditions
        for kw in ['require', 'if', 'for', 'while', 'assert']:
            for m in re.finditer(rf'\b{kw}\b\s*\(', code):
                nodes.append({
                    'type': 'CONDITION' if kw in ('require', 'assert', 'if') else 'LOOP',
                    'name': f'{kw}_{m.start()}',
                    'start': m.start(),
                    'end': m.end(),
                    'code': code[m.start():m.end()+50]
                })

        # 5) Function calls and assignments (as light-weight nodes)
        # function call pattern: name(...)
        for m in re.finditer(r'(\w+)\s*\(', code):
            name = m.group(1)
            # skip keywords
            if name in ('if', 'for', 'while', 'require', 'assert', 'return'):
                continue
            nodes.append({
                'type': 'CALL',
                'name': name,
                'start': m.start(),
                'end': m.end(),
                'code': code[m.start():m.end()+20]
            })

        # Optional: sort nodes by their position in source for deterministic graph construction
        nodes.sort(key=lambda n: n.get('start', 0))

        return nodes
    
    def build_graph(self, code: str) -> nx.DiGraph:
        """
        Build a directed graph representing code structure
        
        Args:
            code: Solidity contract source code
            
        Returns:
            NetworkX directed graph
        """
        graph = nx.DiGraph()
        nodes = self.extract_ast_nodes(code)
        
        # Add nodes to graph
        for i, node in enumerate(nodes):
            graph.add_node(i, **node)
        
        # Add edges based on control flow and data dependencies
        for i in range(len(nodes) - 1):
            graph.add_edge(i, i + 1, relation='control_flow')
            
        return graph
    
    def graph_to_tensors(self, graph: nx.DiGraph) -> Dict[str, torch.Tensor]:
        """
        Convert NetworkX graph to tensor format for neural network input
        
        Args:
            graph: NetworkX directed graph
            
        Returns:
            Dictionary with graph tensors
        """
        num_nodes = len(graph.nodes())
        
        if num_nodes == 0:
            # Handle empty graph case
            return {
                'node_features': torch.zeros(1, len(self.node_types)),
                'edge_index': torch.zeros(2, 0, dtype=torch.long),
                'edge_attr': torch.zeros(0, 1)
            }
        
        # Node features (one-hot encoding of node types)
        node_features = torch.zeros(num_nodes, len(self.node_types))
        for i, (node_id, data) in enumerate(graph.nodes(data=True)):
            node_type = data.get('type', 'UNKNOWN')
            if node_type in self.node_types:
                type_idx = self.node_types.index(node_type)
                node_features[i, type_idx] = 1.0
        
        # Edge connections
        edges = list(graph.edges())
        if edges:
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
            edge_attr = torch.ones(len(edges), 1)  # Simple edge attributes
        else:
            edge_index = torch.zeros(2, 0, dtype=torch.long)
            edge_attr = torch.zeros(0, 1)
        
        return {
            'node_features': node_features,
            'edge_index': edge_index,
            'edge_attr': edge_attr
        }

class GGNN(nn.Module):
    """
    Gated Graph Neural Network for processing Code Property Graphs
    """
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int = 3):
        super(GGNN, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        
        # Input projection
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        # GRU cells for each layer
        self.gru_cells = nn.ModuleList([
            nn.GRUCell(hidden_dim, hidden_dim) for _ in range(num_layers)
        ])
        
        # Message passing networks
        self.message_nets = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)
        ])
        
        # Output projection
        self.output_projection = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, node_features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through GGNN
        
        Args:
            node_features: Node feature tensor [num_nodes, input_dim]
            edge_index: Edge connectivity [2, num_edges]
            
        Returns:
            Graph embedding tensor [output_dim]
        """
        # Initial hidden states
        hidden = torch.tanh(self.input_projection(node_features))
        
        # Message passing layers
        for layer in range(self.num_layers):
            # Aggregate messages from neighbors
            messages = torch.zeros_like(hidden)
            
            if edge_index.size(1) > 0:  # Check if there are edges
                source_nodes = edge_index[0]
                target_nodes = edge_index[1]
                
                # Compute messages
                source_hidden = hidden[source_nodes]
                transformed_messages = self.message_nets[layer](source_hidden)
                
                # Aggregate messages by target node
                messages.index_add_(0, target_nodes, transformed_messages)
            
            # Update hidden states using GRU
            hidden = self.gru_cells[layer](messages, hidden)
        
        # Global pooling (mean pooling over all nodes)
        graph_embedding = torch.mean(hidden, dim=0)
        
        # Output projection
        output = self.output_projection(graph_embedding)
        
        return output

class StructuralFeatureExtractor:
    """
    Main class for extracting structural features from contracts
    """
    
    def __init__(self, hidden_dim: int = 128, output_dim: int = 256):
        self.cpg_builder = CodePropertyGraph()
        self.ggnn = GGNN(
            input_dim=len(self.cpg_builder.node_types),
            hidden_dim=hidden_dim,
            output_dim=output_dim
        )
        
    def extract_features(self, code: str) -> torch.Tensor:
        """
        Extract structural features from a single contract
        
        Args:
            code: Solidity contract source code
            
        Returns:
            Structural feature embedding
        """
        # Build Code Property Graph
        graph = self.cpg_builder.build_graph(code)
        
        # Convert to tensors
        graph_tensors = self.cpg_builder.graph_to_tensors(graph)
        
        # Extract features using GGNN
        with torch.no_grad():
            features = self.ggnn(
                graph_tensors['node_features'],
                graph_tensors['edge_index']
            )
        
        return features
    
    def extract_batch_features(self, contracts: List[str]) -> torch.Tensor:
        """
        Extract structural features for a batch of contracts
        
        Args:
            contracts: List of contract source codes
            
        Returns:
            Batch of structural feature embeddings
        """
        features = []
        
        for i, code in enumerate(contracts):
            logger.info(f"Extracting structural features for contract {i+1}/{len(contracts)}")
            feature = self.extract_features(code)
            features.append(feature)
        
        return torch.stack(features) 