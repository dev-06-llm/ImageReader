"""
Knowledge Map Builder
Constructs semantic graphs from analyzed slides using:
- Embedding-based clustering
- Temporal relationship tracking
- Semantic similarity networks
- Topic modeling for section detection
"""

import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
import networkx as nx
from dataclasses import dataclass
import json

@dataclass
class ClusterInfo:
    cluster_id: str
    slides: List[str]
    topic_label: str
    representative_slide: str
    size: int

class KnowledgeMapBuilder:
    """Builds knowledge maps from slide embeddings and content"""
    
    def __init__(self, embedding_dim: int = 768):
        self.embedding_dim = embedding_dim
        self.graph = nx.DiGraph()
        self.clusters: Dict[str, ClusterInfo] = {}
        self.slide_embeddings: Dict[str, np.ndarray] = {}
    
    def add_slides(self, slides: List[Any]) -> None:
        """Add analyzed slides to the graph"""
        for i, slide in enumerate(slides):
            node_id = f"slide_{slide.image_id}"
            
            # Add node with attributes
            self.graph.add_node(
                node_id,
                type="slide",
                title=slide.title,
                description=slide.description,
                concepts=slide.key_concepts,
                terms=slide.technical_terms,
                slide_data=slide
            )
            
            # Store embedding if available
            if slide.semantic_embedding:
                self.slide_embeddings[node_id] = np.array(slide.semantic_embedding)
    
    def compute_embeddings(self, vlm_client=None) -> None:
        """Generate embeddings for slides without them"""
        # This would use a sentence transformer or similar
        # For now, placeholder for integration
        pass
    
    def cluster_slides(self, method: str = "dbscan", eps: float = 0.3, 
                      min_samples: int = 3, n_clusters: int = 5) -> Dict[str, ClusterInfo]:
        """Cluster slides based on semantic similarity"""
        
        if not self.slide_embeddings:
            raise ValueError("No embeddings available for clustering")
        
        # Convert embeddings to matrix
        slide_ids = list(self.slide_embeddings.keys())
        embedding_matrix = np.vstack([self.slide_embeddings[sid] for sid in slide_ids])
        
        # Apply clustering
        if method == "dbscan":
            clusterer = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine")
            labels = clusterer.fit_predict(embedding_matrix)
        elif method == "kmeans":
            clusterer = KMeans(n_clusters=n_clusters, random_state=42)
            labels = clusterer.fit_predict(embedding_matrix)
        else:
            raise ValueError(f"Unknown clustering method: {method}")
        
        # Group slides by cluster
        cluster_groups: Dict[int, List[str]] = {}
        for slide_id, label in zip(slide_ids, labels):
            if label not in cluster_groups:
                cluster_groups[label] = []
            cluster_groups[label].append(slide_id)
        
        # Create ClusterInfo objects
        self.clusters = {}
        for cluster_idx, slide_list in cluster_groups.items():
            # Find representative slide (closest to centroid)
            if len(slide_list) > 1:
                cluster_embeddings = [self.slide_embeddings[sid] for sid in slide_list]
                centroid = np.mean(cluster_embeddings, axis=0)
                similarities = [cosine_similarity([centroid], [self.slide_embeddings[sid]])[0][0] 
                               for sid in slide_list]
                rep_idx = np.argmax(similarities)
                representative = slide_list[rep_idx]
            else:
                representative = slide_list[0]
            
            # Generate topic label from representative slide
            rep_slide = next((s for s in self.graph.nodes(data=True) 
                             if s[0] == representative), None)
            topic_label = rep_slide[1].get('title', f'Topic {cluster_idx}') if rep_slide else f'Cluster {cluster_idx}'
            
            cluster_info = ClusterInfo(
                cluster_id=f"cluster_{cluster_idx}",
                slides=slide_list,
                topic_label=topic_label,
                representative_slide=representative,
                size=len(slide_list)
            )
            
            self.clusters[cluster_info.cluster_id] = cluster_info
            
            # Add cluster node to graph
            self.graph.add_node(
                cluster_info.cluster_id,
                type="cluster",
                label=topic_label,
                slides=slide_list,
                size=len(slide_list)
            )
            
            # Connect slides to their cluster
            for slide_id in slide_list:
                self.graph.add_edge(slide_id, cluster_info.cluster_id, 
                                   relationship="belongs_to", weight=0.8)
        
        return self.clusters
    
    def build_temporal_edges(self, slides: List[Any]) -> None:
        """Add edges representing presentation flow"""
        for i in range(len(slides) - 1):
            source_id = f"slide_{slides[i].image_id}"
            target_id = f"slide_{slides[i+1].image_id}"
            
            if source_id in self.graph and target_id in self.graph:
                self.graph.add_edge(
                    source_id, target_id,
                    relationship="temporal",
                    weight=1.0,
                    description="Sequential presentation order"
                )
    
    def build_semantic_edges(self, threshold: float = 0.7) -> List[Tuple[str, str, float]]:
        """Add edges based on semantic similarity"""
        semantic_edges = []
        
        if not self.slide_embeddings:
            return semantic_edges
        
        slide_ids = list(self.slide_embeddings.keys())
        embedding_matrix = np.vstack([self.slide_embeddings[sid] for sid in slide_ids])
        
        # Compute similarity matrix
        similarity_matrix = cosine_similarity(embedding_matrix)
        
        # Add edges for high similarity pairs (non-sequential)
        for i, id1 in enumerate(slide_ids):
            for j, id2 in enumerate(slide_ids):
                if i >= j:  # Skip diagonal and lower triangle
                    continue
                
                similarity = similarity_matrix[i, j]
                
                # Check if already connected temporally
                has_temporal_edge = self.graph.has_edge(id1, id2) or self.graph.has_edge(id2, id1)
                
                if similarity > threshold and not has_temporal_edge:
                    self.graph.add_edge(
                        id1, id2,
                        relationship="semantic",
                        weight=similarity,
                        description=f"High semantic similarity ({similarity:.2f})"
                    )
                    semantic_edges.append((id1, id2, similarity))
        
        return semantic_edges
    
    def detect_sections(self) -> List[Dict[str, Any]]:
        """Detect major sections in the presentation"""
        sections = []
        
        # Use cluster transitions as section boundaries
        sorted_nodes = [n for n in self.graph.nodes() if n.startswith("slide_")]
        
        current_section_slides = []
        current_cluster = None
        
        for slide_id in sorted_nodes:
            # Find which cluster this slide belongs to
            slide_cluster = None
            for cluster_id, cluster_info in self.clusters.items():
                if slide_id in cluster_info.slides:
                    slide_cluster = cluster_id
                    break
            
            if slide_cluster != current_cluster and current_cluster is not None:
                # Section boundary detected
                if current_section_slides:
                    sections.append({
                        "section_id": f"section_{len(sections)}",
                        "slides": current_section_slides,
                        "dominant_cluster": current_cluster,
                        "topic": self.clusters[current_cluster].topic_label
                    })
                current_section_slides = []
            
            current_cluster = slide_cluster
            current_section_slides.append(slide_id)
        
        # Add final section
        if current_section_slides:
            sections.append({
                "section_id": f"section_{len(sections)}",
                "slides": current_section_slides,
                "dominant_cluster": current_cluster,
                "topic": self.clusters.get(current_cluster, {}).topic_label if current_cluster else "Introduction"
            })
        
        return sections
    
    def identify_outliers(self, threshold: float = 0.5) -> List[str]:
        """Identify slides that don't fit well with any cluster"""
        outliers = []
        
        if not self.slide_embeddings:
            return outliers
        
        for slide_id, embedding in self.slide_embeddings.items():
            # Check if slide is in any cluster
            in_cluster = False
            for cluster_info in self.clusters.values():
                if slide_id in cluster_info.slides:
                    in_cluster = True
                    break
            
            if not in_cluster:
                outliers.append(slide_id)
            else:
                # Check if slide is far from cluster centroid
                for cluster_info in self.clusters.values():
                    if slide_id in cluster_info.slides and len(cluster_info.slides) > 1:
                        rep_id = cluster_info.representative_slide
                        similarity = cosine_similarity(
                            [embedding], 
                            [self.slide_embeddings[rep_id]]
                        )[0][0]
                        
                        if similarity < threshold:
                            outliers.append(slide_id)
        
        return outliers
    
    def get_graph_statistics(self) -> Dict[str, Any]:
        """Compute statistics about the knowledge graph"""
        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "slide_nodes": len([n for n in self.graph.nodes() if n.startswith("slide_")]),
            "cluster_nodes": len([n for n in self.graph.nodes() if n.startswith("cluster_")]),
            "num_clusters": len(self.clusters),
            "avg_degree": sum(dict(self.graph.degree()).values()) / self.graph.number_of_nodes() if self.graph.number_of_nodes() > 0 else 0,
            "density": nx.density(self.graph)
        }
    
    def export_graph(self, format: str = "json") -> str:
        """Export graph in specified format"""
        if format == "json":
            graph_data = nx.node_link_data(self.graph)
            return json.dumps(graph_data, indent=2, default=str)
        elif format == "gexf":
            # For Gephi visualization
            import io
            buffer = io.BytesIO()
            nx.write_gexf(self.graph, buffer)
            return buffer.getvalue().decode('utf-8')
        else:
            raise ValueError(f"Unsupported export format: {format}")
    
    def visualize_2d(self) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Project graph to 2D for visualization"""
        if not self.slide_embeddings:
            return np.array([]), np.array([]), []
        
        slide_ids = list(self.slide_embeddings.keys())
        embedding_matrix = np.vstack([self.slide_embeddings[sid] for sid in slide_ids])
        
        # Reduce to 2D using PCA
        pca = PCA(n_components=2)
        reduced = pca.fit_transform(embedding_matrix)
        
        return reduced[:, 0], reduced[:, 1], slide_ids


if __name__ == "__main__":
    print("Knowledge Map Builder Module Loaded")
    print("Features:")
    print("- Semantic clustering of slides")
    print("- Temporal and semantic edge construction")
    print("- Section detection")
    print("- Outlier identification")
    print("- Graph export (JSON, GEXF)")
    print("- 2D visualization support")
