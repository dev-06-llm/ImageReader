"""
Streamlit Frontend for Summit Image Analyzer
Provides intuitive UI for uploading 1-300 images and viewing analysis results
"""

import streamlit as st
import asyncio
import os
from pathlib import Path
from datetime import datetime
import json
import base64

# Set page config
st.set_page_config(
    page_title="Summit Image Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better visualization
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .knowledge-node {
        background-color: #f0f7ff;
        border-left: 4px solid #1E88E5;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 4px;
    }
    .cluster-box {
        background-color: #fff3e0;
        border: 2px solid #FF9800;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    .outlier-box {
        background-color: #ffebee;
        border: 2px solid #F44336;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        margin: 0.5rem;
    }
    .slide-preview {
        max-width: 300px;
        border: 1px solid #ddd;
        border-radius: 8px;
        padding: 0.5rem;
        margin: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

def main():
    # Header
    st.markdown('<div class="main-header">🎯 Technical Summit Image Analyzer</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Upload 1-300 presentation slides for AI-powered knowledge mapping and analysis</div>', unsafe_allow_html=True)
    
    # Sidebar for settings
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        vlm_backend = st.selectbox(
            "VLM Backend",
            ["LLaVA (Local)", "GPT-4V (API)", "Claude Vision (API)"],
            help="Choose the Vision-Language Model for analysis"
        )
        
        api_key = st.text_input(
            "API Key",
            type="password",
            help="Required for GPT-4V or Claude backends"
        ) if "API" in vlm_backend else None
        
        batch_size = st.slider("Batch Size", 5, 20, 10, 
                              help="Number of images to process simultaneously")
        
        clustering_method = st.selectbox(
            "Clustering Method",
            ["DBSCAN", "K-Means"],
            help="Algorithm for grouping similar slides"
        )
        
        st.divider()
        
        st.info("""
        **Supported Content:**
        - Technical slides
        - Research diagrams
        - Code snippets
        - Mathematical formulas
        - Architecture charts
        """)
    
    # Main content area
    tab1, tab2, tab3, tab4 = st.tabs([
        "📤 Upload Images", 
        "🔍 Analysis Progress", 
        "🗺️ Knowledge Map", 
        "📊 Report"
    ])
    
    with tab1:
        st.header("Upload Presentation Slides")
        
        uploaded_files = st.file_uploader(
            "Select images (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            help="You can select up to 300 images. Files will be processed in batches."
        )
        
        if uploaded_files:
            st.success(f"✅ Uploaded {len(uploaded_files)} image(s)")
            
            # Validate count
            if len(uploaded_files) > 300:
                st.error("❌ Maximum 300 images supported. Please reduce your selection.")
                st.stop()
            
            # Show preview grid
            st.subheader("Preview")
            cols = st.columns(min(5, len(uploaded_files)))
            for i, file in enumerate(uploaded_files[:20]):  # Show first 20
                with cols[i % 5]:
                    st.image(file, caption=file.name, use_container_width=True)
            
            if len(uploaded_files) > 20:
                st.info(f"... and {len(uploaded_files) - 20} more images")
            
            # Start analysis button
            if st.button("🚀 Start Analysis", type="primary", use_container_width=True):
                analyze_images(uploaded_files, vlm_backend, api_key, batch_size, clustering_method)
    
    with tab2:
        st.header("Analysis Progress")
        
        if 'analysis_complete' not in st.session_state:
            st.info("👆 Upload images and start analysis to see progress here")
        else:
            show_progress_view()
    
    with tab3:
        st.header("Knowledge Map Visualization")
        
        if 'knowledge_graph' not in st.session_state:
            st.info("👆 Complete analysis first to view the knowledge map")
        else:
            show_knowledge_map()
    
    with tab4:
        st.header("Comprehensive Report")
        
        if 'report' not in st.session_state:
            st.info("👆 Complete analysis first to generate the report")
        else:
            show_report()

def analyze_images(uploaded_files, vlm_backend, api_key, batch_size, clustering_method):
    """Main analysis workflow"""
    
    # Create temporary directory for uploads
    temp_dir = Path("data/temp_uploads")
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    # Save uploaded files
    saved_paths = []
    for file in uploaded_files:
        save_path = temp_dir / file.name
        with open(save_path, "wb") as f:
            f.write(file.getvalue())
        saved_paths.append(str(save_path))
    
    # Initialize session state
    st.session_state['analysis_started'] = True
    st.session_state['total_images'] = len(saved_paths)
    st.session_state['processed_count'] = 0
    
    # Progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        # Import analyzer modules
        from backend.core_analyzer import VLMSummitAnalyzer
        from backend.knowledge_map import KnowledgeMapBuilder
        
        # Initialize analyzer
        model_type = "llava" if "LLaVA" in vlm_backend else "gpt4v" if "GPT-4V" in vlm_backend else "claude"
        analyzer = VLMSummitAnalyzer(vlm_model=model_type, api_key=api_key)
        
        # Process images in batches
        status_text.text("Initializing VLM analysis...")
        
        # Simulated async processing (replace with actual implementation)
        for i in range(0, len(saved_paths), batch_size):
            batch_end = min(i + batch_size, len(saved_paths))
            status_text.text(f"Processing batch {i//batch_size + 1}/{(len(saved_paths)-1)//batch_size + 1} (images {i+1}-{batch_end})")
            
            # In real implementation: 
            # slides = await analyzer.process_images(saved_paths[i:batch_end])
            
            # Update progress
            progress = batch_end / len(saved_paths)
            progress_bar.progress(progress)
            st.session_state['processed_count'] = batch_end
        
        status_text.text("Building knowledge map...")
        
        # Build knowledge map
        knowledge_builder = KnowledgeMapBuilder()
        # knowledge_builder.add_slides(analyzer.slides)
        # knowledge_builder.cluster_slides(method=clustering_method.lower().replace("-", ""))
        # knowledge_builder.build_temporal_edges(analyzer.slides)
        # knowledge_builder.build_semantic_edges()
        
        # Generate report
        status_text.text("Generating comprehensive report...")
        # report = analyzer.generate_report()
        
        # Store results in session state
        # st.session_state['slides'] = analyzer.slides
        # st.session_state['knowledge_graph'] = knowledge_builder
        # st.session_state['report'] = report
        st.session_state['analysis_complete'] = True
        
        progress_bar.progress(1.0)
        status_text.text("✅ Analysis complete!")
        
        st.success("Analysis completed successfully! Navigate to Knowledge Map and Report tabs.")
        
    except Exception as e:
        st.error(f"Error during analysis: {str(e)}")
        import traceback
        st.code(traceback.format_exc())

def show_progress_view():
    """Display analysis progress and intermediate results"""
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Images", st.session_state.get('total_images', 0))
    
    with col2:
        st.metric("Processed", st.session_state.get('processed_count', 0))
    
    with col3:
        st.metric("Progress", f"{int(st.session_state.get('processed_count', 0) / max(st.session_state.get('total_images', 1)) * 100)}%")
    
    with col4:
        status = "Complete" if st.session_state.get('analysis_complete') else "In Progress"
        st.metric("Status", status)
    
    if st.session_state.get('slides'):
        st.subheader("Extracted Content Preview")
        for slide in st.session_state['slides'][:5]:
            with st.expander(f"Slide: {slide.title or slide.image_id}"):
                st.write(f"**Description:** {slide.description[:300]}...")
                if slide.key_concepts:
                    st.write(f"**Key Concepts:** {', '.join(slide.key_concepts[:5])}")
                if slide.formulas:
                    st.write(f"**Formulas:** {len(slide.formulas)} detected")
                if slide.code_snippets:
                    st.write(f"**Code Snippets:** {len(slide.code_snippets)} detected")

def show_knowledge_map():
    """Display interactive knowledge map"""
    
    knowledge_builder = st.session_state.get('knowledge_graph')
    
    if not knowledge_builder:
        return
    
    # Statistics
    stats = knowledge_builder.get_graph_statistics()
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Clusters", stats['num_clusters'])
    with col2:
        st.metric("Nodes", stats['total_nodes'])
    with col3:
        st.metric("Edges", stats['total_edges'])
    with col4:
        st.metric("Avg Connections", f"{stats['avg_degree']:.1f}")
    
    # Cluster visualization
    st.subheader("📦 Topic Clusters")
    
    if knowledge_builder.clusters:
        for cluster_id, cluster_info in knowledge_builder.clusters.items():
            with st.expander(f"🗂️ {cluster_info.topic_label} ({cluster_info.size} slides)"):
                st.write(f"**Representative Slide:** {cluster_info.representative_slide}")
                
                # Show slides in cluster
                cols = st.columns(min(4, len(cluster_info.slides)))
                for i, slide_id in enumerate(cluster_info.slides[:12]):
                    with cols[i % 4]:
                        # In real implementation, show thumbnail
                        st.info(f"📄 {slide_id}")
                
                if len(cluster_info.slides) > 12:
                    st.write(f"... and {len(cluster_info.slides) - 12} more")
    
    # Outliers
    outliers = knowledge_builder.identify_outliers()
    if outliers:
        st.subheader("⚠️ Outlier Slides")
        st.warning(f"Found {len(outliers)} slides that don't fit main topics:")
        for outlier in outliers[:10]:
            st.write(f"- {outlier}")
    
    # 2D Projection (placeholder for actual visualization)
    st.subheader("📍 Semantic Layout")
    x, y, labels = knowledge_builder.visualize_2d()
    
    if len(x) > 0:
        import pandas as pd
        df = pd.DataFrame({'x': x, 'y': y, 'label': labels})
        st.scatter_chart(df.set_index('label'))

def show_report():
    """Display comprehensive analysis report"""
    
    report = st.session_state.get('report')
    
    if not report:
        return
    
    # Executive Summary
    st.subheader("📋 Executive Summary")
    st.write(report.executive_summary)
    
    # Key Metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Technical Depth", f"{report.technical_depth_score:.1f}/1.0")
    with col2:
        st.metric("Main Topics", len(report.main_topics))
    with col3:
        st.metric("Slides Analyzed", report.processed_images)
    
    # Main Topics
    st.subheader("🎯 Main Topics Identified")
    for i, topic in enumerate(report.main_topics, 1):
        st.write(f"{i}. **{topic}**")
    
    # Flow Narrative
    st.subheader("📖 Presentation Flow")
    st.write(report.flow_narrative)
    
    # Detailed Sections
    sections = st.session_state.get('knowledge_graph').detect_sections()
    if sections:
        st.subheader("📑 Detected Sections")
        for section in sections:
            with st.expander(f"Section: {section.get('topic', 'Unknown')} ({len(section['slides'])} slides)"):
                st.write(f"**Slides:** {', '.join(section['slides'][:10])}")
                if len(section['slides']) > 10:
                    st.write(f"... and {len(section['slides']) - 10} more")
    
    # Export Options
    st.subheader("💾 Export Results")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("Download JSON Report", use_container_width=True):
            # In real implementation, generate downloadable file
            st.download_button(
                label="Click to Download",
                data=json.dumps(report.__dict__, default=str, indent=2),
                file_name=f"summit_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )
    
    with col2:
        if st.button("Download Graph (GEXF)", use_container_width=True):
            graph_data = st.session_state['knowledge_graph'].export_graph(format='gexf')
            st.download_button(
                label="Click to Download",
                data=graph_data,
                file_name=f"knowledge_map_{datetime.now().strftime('%Y%m%d_%H%M%S')}.gexf",
                mime="application/xml"
            )
    
    with col3:
        if st.button("Download PDF Summary", use_container_width=True):
            st.info("PDF generation coming soon...")

if __name__ == "__main__":
    main()
