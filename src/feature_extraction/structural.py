"""
Structural Feature Extraction using CPG and GGNN
Real implementation using Code Property Graph and Gated Graph Neural Networks
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from src.graphs.cpg_builder import CPGBuilder
from src.graphs.cpg_schema import CodePropertyGraph, NodeType, EdgeType

logger = logging.getLogger(__name__)


class GatedGraphNeuralNetwork(nn.Module):
    """
    Gated Graph Neural Network for CPG encoding
    Uses GRU-style message passing over typed edges
    """
    
    def __init__(
        self,
        node_feature_dim: int = 64,
        edge_feature_dim: int = 16,
        hidden_dim: int = 128,
        output_dim: int = 256,
        num_steps: int = 5,
        num_node_types: int = 20,
        num_edge_types: int = 15,
        use_edge_types: bool = True,
        readout_method: str = "mean",
        use_residual: bool = True
    ):
        """
        Initialize GGNN
        
        Args:
            node_feature_dim: Initial node feature dimension
            edge_feature_dim: Edge feature dimension
            hidden_dim: Hidden state dimension
            output_dim: Final output dimension
            num_steps: Number of propagation steps
            num_node_types: Number of node type categories
            num_edge_types: Number of edge type categories
            use_edge_types: Whether to use typed edges
            readout_method: Graph-level readout method
            use_residual: Whether to use residual connections
        """
        super().__init__()
        
        self.node_feature_dim = node_feature_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_steps = num_steps
        self.use_edge_types = use_edge_types
        self.readout_method = readout_method
        self.use_residual = use_residual
        
        # Node type embeddings
        self.node_type_embedding = nn.Embedding(num_node_types, node_feature_dim)
        
        # Edge type embeddings
        if use_edge_types:
            self.edge_type_embedding = nn.Embedding(num_edge_types, edge_feature_dim)
        
        # Initial projection to hidden dimension
        self.input_projection = nn.Linear(node_feature_dim, hidden_dim)
        
        # GRU for message passing
        if use_edge_types:
            self.gru = nn.GRUCell(hidden_dim + edge_feature_dim, hidden_dim)
        else:
            self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        
        # Message transformation
        self.message_transform = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Readout layers
        if readout_method == "attention":
            self.attention_weights = nn.Linear(hidden_dim, 1)
        elif readout_method == "gated":
            self.gate = nn.Linear(hidden_dim, 1)
        
        # Output projection
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim)
        )
        
        logger.info(f"Initialized GGNN with {num_steps} steps, hidden_dim={hidden_dim}")
    
    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_types: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through GGNN
        
        Args:
            node_features: Node feature tensor [num_nodes, node_feature_dim]
            edge_index: Edge connectivity [2, num_edges]
            edge_types: Edge type indices [num_edges] (optional)
            batch: Batch assignment for nodes [num_nodes] (optional)
            
        Returns:
            Graph-level embedding [batch_size, output_dim]
        """
        # Project node features to hidden dimension
        h = self.input_projection(node_features)  # [num_nodes, hidden_dim]
        
        # Message passing for num_steps iterations
        for step in range(self.num_steps):
            h_prev = h
            
            # Aggregate messages from neighbors
            messages = self._aggregate_messages(h, edge_index, edge_types)
            
            # Update node states with GRU
            h = self.gru(messages, h)
            
            # Residual connection
            if self.use_residual and step > 0:
                h = h + h_prev
        
        # Graph-level readout
        graph_embedding = self._readout(h, batch)
        
        # Final projection
        output = self.output_projection(graph_embedding)
        
        return output
    
    def _aggregate_messages(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_types: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Aggregate messages from neighboring nodes
        
        Args:
            h: Current node hidden states [num_nodes, hidden_dim]
            edge_index: Edge connectivity [2, num_edges]
            edge_types: Edge type indices [num_edges]
            
        Returns:
            Aggregated messages [num_nodes, hidden_dim]
        """
        num_nodes = h.size(0)
        
        # Get source and target nodes
        source_nodes = edge_index[0]  # [num_edges]
        target_nodes = edge_index[1]  # [num_edges]
        
        # Get messages from source nodes
        source_features = h[source_nodes]  # [num_edges, hidden_dim]
        
        # Transform messages
        messages = self.message_transform(source_features)  # [num_edges, hidden_dim]
        
        # Incorporate edge type information
        if self.use_edge_types and edge_types is not None:
            edge_embeddings = self.edge_type_embedding(edge_types)  # [num_edges, edge_feature_dim]
            messages = torch.cat([messages, edge_embeddings], dim=-1)  # [num_edges, hidden_dim + edge_feature_dim]
        
        # Aggregate messages to target nodes (sum aggregation)
        aggregated = torch.zeros(
            num_nodes, messages.size(-1),
            dtype=messages.dtype, device=messages.device
        )
        aggregated.index_add_(0, target_nodes, messages)
        
        return aggregated
    
    def _readout(self, h: torch.Tensor, batch: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Graph-level readout from node embeddings
        
        Args:
            h: Node hidden states [num_nodes, hidden_dim]
            batch: Batch assignment [num_nodes]
            
        Returns:
            Graph-level embedding [batch_size, hidden_dim]
        """
        if batch is None:
            # Single graph case
            batch = torch.zeros(h.size(0), dtype=torch.long, device=h.device)
        
        num_graphs = batch.max().item() + 1
        
        if self.readout_method == "mean":
            # Mean pooling
            graph_embedding = torch.zeros(
                num_graphs, h.size(-1),
                dtype=h.dtype, device=h.device
            )
            for i in range(num_graphs):
                mask = (batch == i)
                graph_embedding[i] = h[mask].mean(dim=0)
        
        elif self.readout_method == "attention":
            # Attention pooling
            attention_scores = self.attention_weights(h).squeeze(-1)  # [num_nodes]
            
            graph_embedding = torch.zeros(
                num_graphs, h.size(-1),
                dtype=h.dtype, device=h.device
            )
            for i in range(num_graphs):
                mask = (batch == i)
                scores = attention_scores[mask]
                weights = F.softmax(scores, dim=0)
                graph_embedding[i] = (h[mask] * weights.unsqueeze(-1)).sum(dim=0)
        
        elif self.readout_method == "gated":
            # Gated pooling
            gates = torch.sigmoid(self.gate(h))  # [num_nodes, 1]
            
            graph_embedding = torch.zeros(
                num_graphs, h.size(-1),
                dtype=h.dtype, device=h.device
            )
            for i in range(num_graphs):
                mask = (batch == i)
                gated_h = h[mask] * gates[mask]
                graph_embedding[i] = gated_h.sum(dim=0)
        
        else:
            raise ValueError(f"Unknown readout method: {self.readout_method}")
        
        return graph_embedding


class StructuralFeatureExtractor:
    """
    Structural feature extractor using CPG and GGNN
    Replaces regex-based mock implementation with real parser-backed analysis
    """
    
    def __init__(
        self,
        hidden_dim: int = 128,
        output_dim: int = 256,
        num_propagation_steps: int = 5,
        use_edge_types: bool = True,
        readout_method: str = "mean",
        use_residual: bool = True,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Initialize structural feature extractor
        
        Args:
            hidden_dim: GGNN hidden dimension
            output_dim: Output embedding dimension
            num_propagation_steps: Number of message passing steps
            use_edge_types: Whether to use typed edges
            readout_method: Graph readout method
            use_residual: Use residual connections
            device: Device for computation
        """
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.device = device
        
        # Initialize CPG builder
        self.cpg_builder = CPGBuilder()
        
        # Initialize GGNN
        self.ggnn = GatedGraphNeuralNetwork(
            node_feature_dim=64,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_steps=num_propagation_steps,
            use_edge_types=use_edge_types,
            readout_method=readout_method,
            use_residual=use_residual
        ).to(device)
        
        # Node type to index mapping
        self.node_type_to_idx = {nt: i for i, nt in enumerate(NodeType)}
        self.edge_type_to_idx = {et: i for i, et in enumerate(EdgeType)}
        
        logger.info(f"Initialized StructuralFeatureExtractor with CPG+GGNN on {device}")
    
    def extract_features(self, code: str) -> torch.Tensor:
        """
        Extract structural features from a single contract
        
        Args:
            code: Solidity source code
            
        Returns:
            Structural feature embedding [output_dim]
        """
        # Build CPG
        cpg = self.cpg_builder.build_from_code(code)
        
        # Convert CPG to graph tensors
        node_features, edge_index, edge_types = self._cpg_to_tensors(cpg)
        
        # Run GGNN
        with torch.no_grad():
            self.ggnn.eval()
            embedding = self.ggnn(node_features, edge_index, edge_types)
        
        return embedding.squeeze(0)  # [output_dim]
    
    def extract_batch_features(self, codes: List[str]) -> torch.Tensor:
        """
        Extract structural features for a batch of contracts
        
        Args:
            codes: List of Solidity source codes
            
        Returns:
            Batch of structural embeddings [batch_size, output_dim]
        """
        batch_embeddings = []
        
        for i, code in enumerate(codes):
            logger.info(f"Extracting structural features {i+1}/{len(codes)}")
            try:
                embedding = self.extract_features(code)
                batch_embeddings.append(embedding)
            except Exception as e:
                logger.error(f"Failed to extract features from contract {i}: {e}")
                # Use zero embedding as fallback
                batch_embeddings.append(torch.zeros(self.output_dim, device=self.device))
        
        return torch.stack(batch_embeddings)
    
    def _cpg_to_tensors(self, cpg: CodePropertyGraph) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Convert CPG to tensor format for GGNN
        
        Args:
            cpg: Code Property Graph
            
        Returns:
            node_features: [num_nodes, node_feature_dim]
            edge_index: [2, num_edges]
            edge_types: [num_edges]
        """
        # Build node ID to index mapping
        node_ids = list(cpg._node_index.keys())
        node_id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
        
        # Extract node features
        node_types = []
        for node_id in node_ids:
            node = cpg.get_node(node_id)
            node_type_idx = self.node_type_to_idx.get(node.node_type, 0)
            node_types.append(node_type_idx)
        
        node_type_tensor = torch.tensor(node_types, dtype=torch.long, device=self.device)
        node_features = self.ggnn.node_type_embedding(node_type_tensor)  # [num_nodes, node_feature_dim]
        
        # Extract edges
        sources = []
        targets = []
        edge_type_list = []
        
        for edge in cpg._edge_index:
            if edge.source_id in node_id_to_idx and edge.target_id in node_id_to_idx:
                sources.append(node_id_to_idx[edge.source_id])
                targets.append(node_id_to_idx[edge.target_id])
                edge_type_idx = self.edge_type_to_idx.get(edge.edge_type, 0)
                edge_type_list.append(edge_type_idx)
        
        if len(sources) == 0:
            # Empty graph - create self-loops
            sources = list(range(len(node_ids)))
            targets = list(range(len(node_ids)))
            edge_type_list = [0] * len(node_ids)
        
        edge_index = torch.tensor([sources, targets], dtype=torch.long, device=self.device)
        edge_types = torch.tensor(edge_type_list, dtype=torch.long, device=self.device)
        
        return node_features, edge_index, edge_types
