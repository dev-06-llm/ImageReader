"""
Quick Start Demo Script
Demonstrates the Summit Analyzer workflow with sample data
"""

import asyncio
from pathlib import Path
from backend.core_analyzer import VLMSummitAnalyzer, SlideContent
from backend.knowledge_map import KnowledgeMapBuilder

def create_sample_slides():
    """Create mock slide data for demonstration"""
    samples = [
        SlideContent(
            image_id="intro_01",
            file_path="demo/intro.jpg",
            title="Introduction to Deep Learning",
            description="Overview of neural networks and their applications in modern AI systems",
            key_concepts=["neural networks", "backpropagation", "gradient descent"],
            technical_terms=["ReLU", "softmax", "cross-entropy"],
            formulas=["L = -Σ y_i log(ŷ_i)"],
            code_snippets=[],
            semantic_embedding=[0.8, 0.2, 0.5, 0.1, 0.9]
        ),
        SlideContent(
            image_id="arch_01",
            file_path="demo/architecture.jpg",
            title="CNN Architecture",
            description="Convolutional Neural Network layers and feature extraction process",
            key_concepts=["convolution", "pooling", "feature maps"],
            technical_terms=["stride", "padding", "kernel"],
            formulas=[],
            code_snippets=["nn.Conv2d(in_channels, out_channels, kernel_size=3)"],
            semantic_embedding=[0.7, 0.3, 0.6, 0.2, 0.8]
        ),
        SlideContent(
            image_id="train_01",
            file_path="demo/training.jpg",
            title="Training Methodology",
            description="Batch training with Adam optimizer and learning rate scheduling",
            key_concepts=["batch normalization", "Adam optimizer", "learning rate"],
            technical_terms=["momentum", "decay", "warmup"],
            formulas=["θ_t+1 = θ_t - η·∇L(θ_t)"],
            code_snippets=["optimizer = torch.optim.Adam(model.parameters(), lr=0.001)"],
            semantic_embedding=[0.6, 0.4, 0.5, 0.3, 0.7]
        ),
        SlideContent(
            image_id="results_01",
            file_path="demo/results.jpg",
            title="Experimental Results",
            description="Performance comparison on ImageNet benchmark showing 95% accuracy",
            key_concepts=["accuracy", "confusion matrix", "F1 score"],
            technical_terms=["top-1", "top-5", "baseline"],
            formulas=[],
            code_snippets=[],
            semantic_embedding=[0.5, 0.5, 0.4, 0.4, 0.6]
        ),
        SlideContent(
            image_id="future_01",
            file_path="demo/future.jpg",
            title="Future Work",
            description="Directions for improving model efficiency and generalization",
            key_concepts=["model compression", "transfer learning", "domain adaptation"],
            technical_terms=["pruning", "quantization", "fine-tuning"],
            formulas=[],
            code_snippets=[],
            semantic_embedding=[0.3, 0.7, 0.3, 0.5, 0.4]
        )
    ]
    return samples

def run_demo():
    """Run a complete demo of the summit analyzer"""
    
    print("=" * 60)
    print("🎯 SUMMIT IMAGE ANALYZER - DEMO")
    print("=" * 60)
    
    # Create sample slides
    print("\n📊 Creating sample slide data...")
    slides = create_sample_slides()
    print(f"   Created {len(slides)} sample slides")
    
    # Initialize knowledge map builder
    print("\n🗺️  Building knowledge map...")
    builder = KnowledgeMapBuilder(embedding_dim=5)
    builder.add_slides(slides)
    
    # Add temporal edges
    builder.build_temporal_edges(slides)
    print("   ✓ Added temporal relationships")
    
    # Cluster slides (using low eps for small demo set)
    try:
        clusters = builder.cluster_slides(method="dbscan", eps=0.5, min_samples=2)
        print(f"   ✓ Identified {len(clusters)} topic clusters")
    except Exception as e:
        print(f"   ⚠ Clustering skipped: {e}")
    
    # Build semantic edges
    semantic_edges = builder.build_semantic_edges(threshold=0.6)
    print(f"   ✓ Added {len(semantic_edges)} semantic relationships")
    
    # Detect sections
    sections = builder.detect_sections()
    print(f"   ✓ Detected {len(sections)} presentation sections")
    
    # Get statistics
    stats = builder.get_graph_statistics()
    print("\n📈 Knowledge Map Statistics:")
    print(f"   • Total nodes: {stats['total_nodes']}")
    print(f"   • Total edges: {stats['total_edges']}")
    print(f"   • Clusters: {stats['num_clusters']}")
    print(f"   • Average connections: {stats['avg_degree']:.2f}")
    
    # Show cluster information
    if builder.clusters:
        print("\n📦 Topic Clusters:")
        for cluster_id, cluster_info in builder.clusters.items():
            print(f"   • {cluster_info.topic_label}")
            print(f"     Slides: {', '.join(cluster_info.slides)}")
    
    # Export graph
    print("\n💾 Exporting knowledge graph...")
    graph_json = builder.export_graph(format="json")
    print(f"   ✓ Exported graph ({len(graph_json)} bytes)")
    
    # Visualize 2D projection
    x, y, labels = builder.visualize_2d()
    if len(x) > 0:
        print(f"   ✓ Generated 2D projection for {len(x)} slides")
    
    print("\n" + "=" * 60)
    print("✅ DEMO COMPLETE!")
    print("=" * 60)
    print("\nTo run the full application:")
    print("  cd /workspace/summit-analyzer")
    print("  streamlit run frontend/app.py")
    print("\nFeatures demonstrated:")
    print("  ✓ Slide content representation")
    print("  ✓ Temporal relationship tracking")
    print("  ✓ Semantic clustering")
    print("  ✓ Knowledge graph construction")
    print("  ✓ Section detection")
    print("  ✓ Graph export capabilities")
    print("  ✓ 2D visualization support")
    print("=" * 60)

if __name__ == "__main__":
    run_demo()
