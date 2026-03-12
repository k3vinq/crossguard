"""
Protocol-Aware Interaction Semantics
Typed cross-chain primitive extraction and encoding
Replaces shallow regex-based approach with structured protocol semantics
"""

import logging
import torch
import torch.nn as nn
from typing import List, Dict, Any, Optional, Set
from dataclasses import dataclass, field
from enum import Enum
import re

logger = logging.getLogger(__name__)


class PrimitiveType(Enum):
    """Types of cross-chain interaction primitives"""
    # Message handling
    MESSAGE_DISPATCH = "MESSAGE_DISPATCH"
    MESSAGE_RECEIVE = "MESSAGE_RECEIVE"
    
    # Verification
    PROOF_VERIFICATION = "PROOF_VERIFICATION"
    MERKLE_VERIFICATION = "MERKLE_VERIFICATION"
    SIGNATURE_VERIFICATION = "SIGNATURE_VERIFICATION"
    
    # Validator/Quorum
    VALIDATOR_SET_CHECK = "VALIDATOR_SET_CHECK"
    QUORUM_CHECK = "QUORUM_CHECK"
    
    # Replay protection
    NONCE_CONSUME = "NONCE_CONSUME"
    REPLAY_GUARD = "REPLAY_GUARD"
    
    # Finality and binding
    FINALITY_CHECK = "FINALITY_CHECK"
    DOMAIN_SEPARATOR_CHECK = "DOMAIN_SEPARATOR_CHECK"
    CHAIN_ID_CHECK = "CHAIN_ID_CHECK"
    
    # Asset operations
    LOCK_ASSET = "LOCK_ASSET"
    MINT_WRAPPED_ASSET = "MINT_WRAPPED_ASSET"
    BURN_WRAPPED_ASSET = "BURN_WRAPPED_ASSET"
    RELEASE_ASSET = "RELEASE_ASSET"
    ESCROW_MUTATION = "ESCROW_MUTATION"
    
    # Governance
    UPGRADE_OPERATION = "UPGRADE_OPERATION"
    PAUSE_OPERATION = "PAUSE_OPERATION"
    ROLE_GRANT = "ROLE_GRANT"
    ROLE_CHECK = "ROLE_CHECK"
    TIMELOCK_CONSTRAINT = "TIMELOCK_CONSTRAINT"
    MULTISIG_CONSTRAINT = "MULTISIG_CONSTRAINT"
    
    # Oracle
    ORACLE_READ = "ORACLE_READ"
    ORACLE_CONSENSUS_CHECK = "ORACLE_CONSENSUS_CHECK"
    
    # Acknowledgement
    ACKNOWLEDGEMENT_HANDLING = "ACKNOWLEDGEMENT_HANDLING"


@dataclass
class InteractionPrimitive:
    """
    Structured representation of a cross-chain interaction primitive
    """
    primitive_type: PrimitiveType
    function_name: Optional[str] = None
    source_location: Optional[int] = None
    
    # Related entities
    related_state_vars: List[str] = field(default_factory=list)
    related_functions: List[str] = field(default_factory=list)
    
    # Preconditions and postconditions
    preconditions: List[str] = field(default_factory=list)
    postconditions: List[str] = field(default_factory=list)
    
    # Linked operations
    linked_calls: List[str] = field(default_factory=list)
    linked_guards: List[str] = field(default_factory=list)
    
    # Confidence
    confidence: float = 1.0
    extraction_method: str = "pattern"  # pattern | slither | symbolic
    
    # Additional attributes
    attributes: Dict[str, Any] = field(default_factory=dict)


class ProtocolSemanticExtractor:
    """
    Extracts protocol-aware interaction semantics from contracts
    Identifies typed primitives with preconditions/postconditions
    """
    
    def __init__(self):
        # Define extraction patterns for each primitive type
        self.primitive_patterns = self._init_primitive_patterns()
        
        # Invariant patterns
        self.invariant_patterns = self._init_invariant_patterns()
    
    def _init_primitive_patterns(self) -> Dict[PrimitiveType, Dict[str, Any]]:
        """Initialize patterns for primitive detection"""
        return {
            # Message handling
            PrimitiveType.MESSAGE_DISPATCH: {
                'patterns': [r'sendMessage', r'dispatchMessage', r'send\w*Cross', r'bridgeSend'],
                'state_vars': [r'messageNonce', r'outbox'],
                'requires': ['address_valid', 'amount_valid']
            },
            PrimitiveType.MESSAGE_RECEIVE: {
                'patterns': [r'receiveMessage', r'executeMessage', r'receive\w*Cross', r'bridgeReceive'],
                'state_vars': [r'inbox', r'processedMessages'],
                'requires': ['signature_valid', 'not_replayed']
            },
            
            # Verification
            PrimitiveType.PROOF_VERIFICATION: {
                'patterns': [r'verifyProof', r'verify\w*Merkle', r'checkProof', r'validateProof'],
                'state_vars': [r'root', r'validatorSet'],
                'requires': ['proof_valid']
            },
            PrimitiveType.SIGNATURE_VERIFICATION: {
                'patterns': [r'verifySignature', r'ecrecover', r'checkSignature', r'validateSig'],
                'requires': ['signature_valid', 'signer_authorized']
            },
            
            # Validator/Quorum
            PrimitiveType.VALIDATOR_SET_CHECK: {
                'patterns': [r'checkValidator', r'isValidator', r'validatorSet', r'updateValidators'],
                'state_vars': [r'validators', r'validatorCount'],
                'requires': ['validator_authorized']
            },
            PrimitiveType.QUORUM_CHECK: {
                'patterns': [r'checkQuorum', r'hasQuorum', r'threshold', r'requiredSignatures'],
                'state_vars': [r'quorum', r'threshold'],
                'requires': ['quorum_reached']
            },
            
            # Replay protection
            PrimitiveType.NONCE_CONSUME: {
                'patterns': [r'consumeNonce', r'incrementNonce', r'useNonce', r'nonce\+\+'],
                'state_vars': [r'nonce', r'messageNonce'],
                'requires': ['nonce_valid'],
                'postconditions': ['nonce_incremented']
            },
            PrimitiveType.REPLAY_GUARD: {
                'patterns': [r'processedMessages', r'usedMessages', r'messageHash', r'nonReentrant'],
                'state_vars': [r'processed', r'used'],
                'requires': ['not_processed']
            },
            
            # Binding checks
            PrimitiveType.DOMAIN_SEPARATOR_CHECK: {
                'patterns': [r'DOMAIN_SEPARATOR', r'domainSeparator', r'chainId'],
                'requires': ['domain_valid']
            },
            PrimitiveType.CHAIN_ID_CHECK: {
                'patterns': [r'chainId', r'sourceChain', r'targetChain', r'destinationChain'],
                'requires': ['chain_id_valid']
            },
            
            # Asset operations
            PrimitiveType.LOCK_ASSET: {
                'patterns': [r'lock', r'lockAsset', r'deposit', r'escrow'],
                'state_vars': [r'locked', r'balance', r'escrow'],
                'requires': ['amount_valid', 'allowance_sufficient'],
                'postconditions': ['asset_locked', 'balance_updated']
            },
            PrimitiveType.MINT_WRAPPED_ASSET: {
                'patterns': [r'mint', r'mintWrapped', r'issue'],
                'state_vars': [r'totalSupply', r'balances'],
                'requires': ['proof_valid', 'not_replayed'],
                'postconditions': ['supply_increased', 'balance_increased']
            },
            PrimitiveType.BURN_WRAPPED_ASSET: {
                'patterns': [r'burn', r'burnWrapped', r'redeem'],
                'state_vars': [r'totalSupply', r'balances'],
                'requires': ['balance_sufficient'],
                'postconditions': ['supply_decreased', 'balance_decreased']
            },
            PrimitiveType.RELEASE_ASSET: {
                'patterns': [r'release', r'unlock', r'withdraw'],
                'state_vars': [r'locked', r'balance'],
                'requires': ['proof_valid', 'amount_valid'],
                'postconditions': ['asset_released', 'balance_updated']
            },
            
            # Governance
            PrimitiveType.UPGRADE_OPERATION: {
                'patterns': [r'upgrade', r'upgradeTo', r'setImplementation'],
                'state_vars': [r'implementation', r'admin'],
                'requires': ['admin_authorized', 'timelock_passed'],
                'postconditions': ['implementation_updated']
            },
            PrimitiveType.PAUSE_OPERATION: {
                'patterns': [r'pause', r'unpause', r'setPaused'],
                'state_vars': [r'paused'],
                'requires': ['admin_authorized'],
                'postconditions': ['paused_updated']
            },
            PrimitiveType.MULTISIG_CONSTRAINT: {
                'patterns': [r'multiSig', r'executeTransaction', r'confirmTransaction'],
                'state_vars': [r'owners', r'required', r'confirmations'],
                'requires': ['quorum_reached', 'owner_confirmed']
            },
            PrimitiveType.TIMELOCK_CONSTRAINT: {
                'patterns': [r'timelock', r'delay', r'executeAfter', r'queueTransaction'],
                'state_vars': [r'delay', r'timestamp'],
                'requires': ['delay_passed']
            },
        }
    
    def _init_invariant_patterns(self) -> Dict[str, List[str]]:
        """Initialize invariant check patterns"""
        return {
            'conservation_of_value': [
                r'balanceOf.*==.*totalSupply',
                r'locked.*==.*minted'
            ],
            'exactly_once': [
                r'processedMessages',
                r'nonReentrant',
                r'!used\[',
                r'require\(!processed'
            ],
            'replay_protection': [
                r'nonce',
                r'messageHash',
                r'processedMessages'
            ],
            'quorum_correctness': [
                r'signatures\.length.*>=.*required',
                r'count.*>=.*threshold'
            ],
            'domain_separation': [
                r'DOMAIN_SEPARATOR',
                r'chainId',
                r'block\.chainid'
            ]
        }
    
    def extract_primitives(self, code: str) -> List[InteractionPrimitive]:
        """
        Extract interaction primitives from contract code
        
        Args:
            code: Solidity source code
            
        Returns:
            List of extracted primitives
        """
        primitives = []
        
        # Extract each primitive type
        for prim_type, pattern_info in self.primitive_patterns.items():
            found_primitives = self._extract_primitive_type(
                code, prim_type, pattern_info
            )
            primitives.extend(found_primitives)
        
        # Link primitives to form workflows
        self._link_primitives(primitives, code)
        
        logger.info(f"Extracted {len(primitives)} interaction primitives")
        return primitives
    
    def _extract_primitive_type(
        self,
        code: str,
        prim_type: PrimitiveType,
        pattern_info: Dict[str, Any]
    ) -> List[InteractionPrimitive]:
        """Extract primitives of a specific type"""
        primitives = []
        
        # Check function patterns
        for pattern in pattern_info.get('patterns', []):
            matches = re.finditer(pattern, code, re.IGNORECASE)
            for match in matches:
                # Create primitive
                primitive = InteractionPrimitive(
                    primitive_type=prim_type,
                    source_location=match.start(),
                    extraction_method="pattern"
                )
                
                # Extract preconditions from pattern
                primitive.preconditions = pattern_info.get('requires', [])
                primitive.postconditions = pattern_info.get('postconditions', [])
                
                # Try to find function name
                func_match = re.search(r'function\s+(\w+)', code[max(0, match.start()-200):match.start()+50])
                if func_match:
                    primitive.function_name = func_match.group(1)
                
                primitives.append(primitive)
        
        # Check state variable patterns
        for var_pattern in pattern_info.get('state_vars', []):
            if re.search(var_pattern, code, re.IGNORECASE):
                # Found related state variable
                for prim in primitives:
                    if prim.primitive_type == prim_type:
                        matches = re.finditer(var_pattern, code, re.IGNORECASE)
                        prim.related_state_vars.extend([m.group(0) for m in matches])
        
        return primitives
    
    def _link_primitives(self, primitives: List[InteractionPrimitive], code: str) -> None:
        """Link related primitives to form workflows"""
        # Identify common workflows
        workflows = {
            'lock_mint': [PrimitiveType.LOCK_ASSET, PrimitiveType.MINT_WRAPPED_ASSET],
            'burn_release': [PrimitiveType.BURN_WRAPPED_ASSET, PrimitiveType.RELEASE_ASSET],
            'verify_execute': [PrimitiveType.PROOF_VERIFICATION, PrimitiveType.MESSAGE_RECEIVE]
        }
        
        # Link primitives that appear in workflows
        for workflow_name, workflow_types in workflows.items():
            workflow_primitives = [p for p in primitives if p.primitive_type in workflow_types]
            
            if len(workflow_primitives) >= 2:
                # Found potential workflow
                for i, prim in enumerate(workflow_primitives):
                    prim.attributes['workflow'] = workflow_name
                    # Link to other primitives in workflow
                    for other in workflow_primitives[i+1:]:
                        prim.linked_calls.append(other.function_name or "unknown")
    
    def check_invariants(self, code: str, primitives: List[InteractionPrimitive]) -> Dict[str, bool]:
        """
        Check protocol invariants
        
        Args:
            code: Contract code
            primitives: Extracted primitives
            
        Returns:
            Dict of invariant checks
        """
        invariant_results = {}
        
        for invariant_name, patterns in self.invariant_patterns.items():
            satisfied = False
            for pattern in patterns:
                if re.search(pattern, code, re.IGNORECASE):
                    satisfied = True
                    break
            invariant_results[invariant_name] = satisfied
        
        return invariant_results


class InteractionFeatureEncoder(nn.Module):
    """
    Encodes extracted interaction primitives into a fixed-size embedding
    Uses structured feature vector with interpretable mapping
    """
    
    def __init__(self, output_dim: int = 256):
        super().__init__()
        
        self.output_dim = output_dim
        
        # Primitive type counts (one-hot style)
        self.num_primitive_types = len(PrimitiveType)
        
        # Invariant checks (binary features)
        self.num_invariants = 5
        
        # Feature dimension
        self.base_feature_dim = self.num_primitive_types + self.num_invariants + 10  # +10 for additional metrics
        
        # Encoder network
        self.encoder = nn.Sequential(
            nn.Linear(self.base_feature_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, output_dim)
        )
    
    def forward(self, primitive_features: torch.Tensor) -> torch.Tensor:
        """
        Encode primitive features
        
        Args:
            primitive_features: [batch_size, base_feature_dim]
            
        Returns:
            Encoded features [batch_size, output_dim]
        """
        return self.encoder(primitive_features)


class InteractionFeatureExtractor:
    """
    Main interaction feature extractor
    Combines semantic extraction with encoding
    """
    
    def __init__(
        self,
        output_dim: int = 256,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.output_dim = output_dim
        self.device = device
        
        # Initialize extractor and encoder
        self.semantic_extractor = ProtocolSemanticExtractor()
        self.encoder = InteractionFeatureEncoder(output_dim).to(device)
        
        logger.info(f"Initialized InteractionFeatureExtractor on {device}")
    
    def extract_features(self, code: str) -> torch.Tensor:
        """
        Extract interaction features from a single contract
        
        Args:
            code: Solidity source code
            
        Returns:
            Interaction feature embedding [output_dim]
        """
        # Extract primitives
        primitives = self.semantic_extractor.extract_primitives(code)
        
        # Check invariants
        invariants = self.semantic_extractor.check_invariants(code, primitives)
        
        # Create feature vector
        features = self._primitives_to_features(primitives, invariants)
        
        # Encode
        with torch.no_grad():
            self.encoder.eval()
            embedding = self.encoder(features.unsqueeze(0))
        
        return embedding.squeeze(0)
    
    def extract_batch_features(self, codes: List[str]) -> torch.Tensor:
        """
        Extract interaction features for a batch of contracts
        
        Args:
            codes: List of Solidity source codes
            
        Returns:
            Batch of interaction embeddings [batch_size, output_dim]
        """
        batch_embeddings = []
        
        for i, code in enumerate(codes):
            logger.info(f"Extracting interaction features {i+1}/{len(codes)}")
            try:
                embedding = self.extract_features(code)
                batch_embeddings.append(embedding)
            except Exception as e:
                logger.error(f"Failed to extract interaction features from contract {i}: {e}")
                batch_embeddings.append(torch.zeros(self.output_dim, device=self.device))
        
        return torch.stack(batch_embeddings)
    
    def _primitives_to_features(
        self,
        primitives: List[InteractionPrimitive],
        invariants: Dict[str, bool]
    ) -> torch.Tensor:
        """Convert primitives to feature vector"""
        feature_dim = self.encoder.base_feature_dim
        features = torch.zeros(feature_dim, dtype=torch.float32, device=self.device)
        
        # Primitive type counts (positions 0 to num_primitive_types-1)
        primitive_type_counts = {}
        for prim in primitives:
            prim_idx = list(PrimitiveType).index(prim.primitive_type)
            primitive_type_counts[prim_idx] = primitive_type_counts.get(prim_idx, 0) + 1
        
        for idx, count in primitive_type_counts.items():
            if idx < len(PrimitiveType):
                features[idx] = count
        
        # Invariant checks (next 5 positions)
        idx_offset = len(PrimitiveType)
        for i, (inv_name, satisfied) in enumerate(invariants.items()):
            if i < 5:
                features[idx_offset + i] = 1.0 if satisfied else 0.0
        
        # Additional metrics (next 10 positions)
        idx_offset += 5
        features[idx_offset] = len(primitives)  # Total primitives
        features[idx_offset + 1] = len(set(p.primitive_type for p in primitives))  # Unique types
        features[idx_offset + 2] = sum(1 for p in primitives if p.preconditions)  # Has preconditions
        features[idx_offset + 3] = sum(1 for p in primitives if p.postconditions)  # Has postconditions
        features[idx_offset + 4] = sum(1 for p in primitives if p.linked_guards)  # Has guards
        
        # Workflow indicators
        workflow_types = set(p.attributes.get('workflow') for p in primitives if 'workflow' in p.attributes)
        features[idx_offset + 5] = len(workflow_types)
        
        return features
