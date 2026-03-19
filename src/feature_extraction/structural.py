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
        super().__init__()
        
        self.node_feature_dim = node_feature_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_steps = num_steps
        self.use_edge_types = use_edge_types
        self.readout_method = readout_method
        self.use_residual = use_residual
        
        self.node_type_embedding = nn.Embedding(num_node_types, node_feature_dim)
        
        if use_edge_types:
            self.edge_type_embedding = nn.Embedding(num_edge_types, edge_feature_dim)
        
        self.input_projection = nn.Linear(node_feature_dim, hidden_dim)
        
        if use_edge_types:
            self.gru = nn.GRUCell(hidden_dim + edge_feature_dim, hidden_dim)
        else:
            self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        
        self.message_transform = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        if readout_method == "attention":
            self.attention_weights = nn.Linear(hidden_dim, 1)
        elif readout_method == "gated":
            self.gate = nn.Linear(hidden_dim, 1)
        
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
        h = self.input_projection(node_features)
        
        for step in range(self.num_steps):
            h_prev = h
            
            messages = self._aggregate_messages(h, edge_index, edge_types)
            
            h = self.gru(messages, h)
            
            if self.use_residual and step > 0:
                h = h + h_prev
        
        graph_embedding = self._readout(h, batch)
        
        output = self.output_projection(graph_embedding)
        
        return output
    
    def _aggregate_messages(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_types: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        num_nodes = h.size(0)
        
        source_nodes = edge_index[0]
        target_nodes = edge_index[1]
        
        source_features = h[source_nodes]
        
        messages = self.message_transform(source_features)
        
        if self.use_edge_types and edge_types is not None:
            edge_embeddings = self.edge_type_embedding(edge_types)
            messages = torch.cat([messages, edge_embeddings], dim=-1)
        
        aggregated = torch.zeros(
            num_nodes, messages.size(-1),
            dtype=messages.dtype, device=messages.device
        )
        aggregated.index_add_(0, target_nodes, messages)
        
        return aggregated
    
    def _readout(self, h: torch.Tensor, batch: Optional[torch.Tensor] = None) -> torch.Tensor:
        if batch is None:
            batch = torch.zeros(h.size(0), dtype=torch.long, device=h.device)
        
        num_graphs = batch.max().item() + 1
        
        if self.readout_method == "mean":
            graph_embedding = torch.zeros(
                num_graphs, h.size(-1),
                dtype=h.dtype, device=h.device
            )
            for i in range(num_graphs):
                mask = (batch == i)
                graph_embedding[i] = h[mask].mean(dim=0)
        
        elif self.readout_method == "attention":
            attention_scores = self.attention_weights(h).squeeze(-1)
            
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
            gates = torch.sigmoid(self.gate(h))
            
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
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.device = device
        
        self.cpg_builder = CPGBuilder()
        
        self.ggnn = GatedGraphNeuralNetwork(
            node_feature_dim=64,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_steps=num_propagation_steps,
            use_edge_types=use_edge_types,
            readout_method=readout_method,
            use_residual=use_residual
        ).to(device)
        
        self.node_type_to_idx = {nt: i for i, nt in enumerate(NodeType)}
        self.edge_type_to_idx = {et: i for i, et in enumerate(EdgeType)}
        
        logger.info(f"Initialized StructuralFeatureExtractor with CPG+GGNN on {device}")
    
    def extract_features(self, code: str) -> torch.Tensor:
        cpg = self.cpg_builder.build_from_code(code)
        
        node_features, edge_index, edge_types = self._cpg_to_tensors(cpg)
        
        with torch.no_grad():
            self.ggnn.eval()
            embedding = self.ggnn(node_features, edge_index, edge_types)
        
        return embedding.squeeze(0)
    
    def extract_batch_features(self, codes: List[str]) -> torch.Tensor:
        batch_embeddings = []
        
        for i, code in enumerate(codes):
            logger.info(f"Extracting structural features {i+1}/{len(codes)}")
            try:
                embedding = self.extract_features(code)
                batch_embeddings.append(embedding)
            except Exception as e:
                logger.error(f"Failed to extract features from contract {i}: {e}")
                batch_embeddings.append(torch.zeros(self.output_dim, device=self.device))
        
        return torch.stack(batch_embeddings)
    
    def _cpg_to_tensors(self, cpg: CodePropertyGraph) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        node_ids = list(cpg._node_index.keys())
        node_id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
        
        node_types = []
        for node_id in node_ids:
            node = cpg.get_node(node_id)
            node_type_idx = self.node_type_to_idx.get(node.node_type, 0)
            node_types.append(node_type_idx)
        
        node_type_tensor = torch.tensor(node_types, dtype=torch.long, device=self.device)
        node_features = self.ggnn.node_type_embedding(node_type_tensor)
        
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
            sources = list(range(len(node_ids)))
            targets = list(range(len(node_ids)))
            edge_type_list = [0] * len(node_ids)
        
        edge_index = torch.tensor([sources, targets], dtype=torch.long, device=self.device)
        edge_types = torch.tensor(edge_type_list, dtype=torch.long, device=self.device)
        
        return node_features, edge_index, edge_types
