"""
Smoke Test for CrossGuard Implementation
Quick validation that all components work together
"""

import torch
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Simple test contract
TEST_CONTRACT = """
pragma solidity ^0.8.0;

contract SimpleBridge {
    mapping(address => uint256) public balances;
    mapping(bytes32 => bool) public processedMessages;
    address public validator;
    
    modifier onlyValidator() {
        require(msg.sender == validator, "Not validator");
        _;
    }
    
    function lockAndMint(uint256 amount, bytes32 messageHash) external {
        require(!processedMessages[messageHash], "Already processed");
        require(amount > 0, "Invalid amount");
        
        processedMessages[messageHash] = true;
        balances[msg.sender] += amount;
    }
    
    function burnAndRelease(uint256 amount) external onlyValidator {
        require(balances[msg.sender] >= amount, "Insufficient balance");
        balances[msg.sender] -= amount;
    }
}
"""


def test_cpg_extraction():
    """Test CPG extraction"""
    logger.info("Testing CPG extraction...")
    
    from src.graphs.cpg_builder import CPGBuilder
    
    builder = CPGBuilder()
    cpg = builder.build_from_code(TEST_CONTRACT)
    
    stats = cpg.get_statistics()
    logger.info(f"CPG Stats: {stats}")
    
    assert stats['num_nodes'] > 0, "CPG should have nodes"
    assert stats['num_edges'] > 0, "CPG should have edges"
    
    logger.info("✓ CPG extraction passed")


def test_ggnn():
    """Test GGNN encoding"""
    logger.info("Testing GGNN...")
    
    from src.feature_extraction.structural import StructuralFeatureExtractor
    
    extractor = StructuralFeatureExtractor(
        hidden_dim=128,
        output_dim=256,
        num_propagation_steps=3,
        device='cpu'
    )
    
    embedding = extractor.extract_features(TEST_CONTRACT)
    
    assert embedding.shape == (256,), f"Expected shape (256,), got {embedding.shape}"
    assert not torch.isnan(embedding).any(), "Embedding contains NaN"
    
    logger.info(f"✓ GGNN passed - embedding shape: {embedding.shape}")


def test_interaction_extraction():
    """Test interaction feature extraction"""
    logger.info("Testing interaction extraction...")
    
    from src.interaction.primitives import InteractionFeatureExtractor
    
    extractor = InteractionFeatureExtractor(output_dim=256, device='cpu')
    embedding = extractor.extract_features(TEST_CONTRACT)
    
    assert embedding.shape == (256,), f"Expected shape (256,), got {embedding.shape}"
    assert not torch.isnan(embedding).any(), "Embedding contains NaN"
    
    logger.info(f"✓ Interaction extraction passed - embedding shape: {embedding.shape}")


def test_textual_extraction():
    """Test textual feature extraction"""
    logger.info("Testing textual extraction...")
    
    from src.feature_extraction.textual import TextualFeatureExtractor
    
    extractor = TextualFeatureExtractor(
        model_name='microsoft/codebert-base',
        max_length=512,
        pooling='cls',
        device='cpu'
    )
    
    embedding = extractor.extract_features(TEST_CONTRACT)
    
    assert embedding.shape == (768,), f"Expected shape (768,), got {embedding.shape}"
    assert not torch.isnan(embedding).any(), "Embedding contains NaN"
    
    logger.info(f"✓ Textual extraction passed - embedding shape: {embedding.shape}")


def test_fusion():
    """Test multi-modal fusion"""
    logger.info("Testing fusion...")
    
    from src.fusion.attention_fusion import MultiModalFeatureFusion
    
    fusion = MultiModalFeatureFusion(
        structural_dim=256,
        textual_dim=768,
        interaction_dim=256,
        shared_dim=256
    )
    
    # Create dummy features
    structural = torch.randn(2, 256)
    textual = torch.randn(2, 768)
    interaction = torch.randn(2, 256)
    
    fused, weights, contributions = fusion(structural, textual, interaction)
    
    assert fused.shape == (2, 256), f"Expected shape (2, 256), got {fused.shape}"
    assert weights.shape == (2, 3), f"Expected weights shape (2, 3), got {weights.shape}"
    assert not torch.isnan(fused).any(), "Fused embedding contains NaN"
    assert abs(weights.sum(dim=1).mean().item() - 1.0) < 0.01, "Weights should sum to 1"
    
    logger.info(f"✓ Fusion passed")
    logger.info(f"  Modality contributions: {contributions}")


def test_prototypical_network():
    """Test prototypical network"""
    logger.info("Testing prototypical network...")
    
    from src.classification.prototypical_net import FewShotLearner
    
    learner = FewShotLearner(
        feature_dim=256,
        hidden_dim=128,
        n_way=3,
        k_shot=1,
        device='cpu'
    )
    
    # Create dummy episode
    support_embeddings = torch.randn(3, 256)  # 3-way, 1-shot
    support_labels = torch.tensor([0, 1, 2])
    query_embeddings = torch.randn(9, 256)  # 3 queries per class
    query_labels = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2])
    
    # Test forward pass
    loss, acc = learner.meta_train_step(
        support_embeddings, support_labels,
        query_embeddings, query_labels
    )
    
    assert not torch.isnan(loss), "Loss is NaN"
    assert 0.0 <= acc <= 1.0, f"Accuracy should be in [0, 1], got {acc}"
    
    logger.info(f"✓ Prototypical network passed - loss: {loss.item():.4f}, acc: {acc:.4f}")


def test_integrated_pipeline():
    """Test integrated pipeline"""
    logger.info("Testing integrated pipeline...")
    
    from src.pipeline.integrated_pipeline import CrossGuardPipeline
    
    pipeline = CrossGuardPipeline(config_path=None, device='cpu')
    
    # Test feature extraction
    features = pipeline.extract_features(TEST_CONTRACT)
    
    assert 'structural' in features
    assert 'textual' in features
    assert 'interaction' in features
    
    logger.info(f"  Structural shape: {features['structural'].shape}")
    logger.info(f"  Textual shape: {features['textual'].shape}")
    logger.info(f"  Interaction shape: {features['interaction'].shape}")
    
    # Test fusion
    batch_features = {
        'structural': features['structural'].unsqueeze(0),
        'textual': features['textual'].unsqueeze(0),
        'interaction': features['interaction'].unsqueeze(0)
    }
    
    result = pipeline.fuse_features(batch_features)
    fused = result['fused_features']
    
    assert fused.shape == (1, 256), f"Expected shape (1, 256), got {fused.shape}"
    
    logger.info(f"✓ Integrated pipeline passed - fused shape: {fused.shape}")
    logger.info(f"  Modality contributions: {result['modality_contributions']}")


def run_all_tests():
    """Run all smoke tests"""
    logger.info("=" * 60)
    logger.info("Starting CrossGuard Smoke Tests")
    logger.info("=" * 60)
    
    tests = [
        ("CPG Extraction", test_cpg_extraction),
        ("GGNN", test_ggnn),
        ("Interaction Extraction", test_interaction_extraction),
        ("Textual Extraction", test_textual_extraction),
        ("Fusion", test_fusion),
        ("Prototypical Network", test_prototypical_network),
        ("Integrated Pipeline", test_integrated_pipeline),
    ]
    
    passed = 0
    failed = 0
    
    for name, test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            logger.error(f"✗ {name} failed: {e}")
            failed += 1
    
    logger.info("=" * 60)
    logger.info(f"Results: {passed} passed, {failed} failed")
    logger.info("=" * 60)
    
    if failed == 0:
        logger.info("🎉 All smoke tests passed!")
    else:
        logger.error(f"⚠️  {failed} test(s) failed")


if __name__ == "__main__":
    run_all_tests()
