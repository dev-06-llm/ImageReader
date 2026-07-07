# Quick Start Guide

## Running the Demo

```bash
cd /workspace/summit-analyzer
python demo.py
```

This will demonstrate the core functionality with sample data.

## Launching the Web Application

```bash
cd /workspace/summit-analyzer
streamlit run frontend/app.py
```

The application will open at `http://localhost:8501`

## Setting Up VLM Backend

### Option 1: Local LLaVA (Recommended for privacy)

1. Install Ollama: https://ollama.ai
2. Download LLaVA model:
   ```bash
   ollama pull llava
   ```
3. The app will automatically connect to `http://localhost:11434`

### Option 2: GPT-4V (Best quality)

1. Get API key from: https://platform.openai.com
2. Enter the key in the app sidebar when using "GPT-4V (API)" option

### Option 3: Claude Vision

1. Get API key from: https://console.anthropic.com
2. Select "Claude Vision (API)" in the app and enter your key

## Example Workflow

1. **Upload**: Select 10-50 slide images from a technical presentation
2. **Configure**: Choose LLaVA backend, batch size 10, DBSCAN clustering
3. **Analyze**: Click "Start Analysis" and watch progress
4. **Explore**: 
   - View topic clusters in Knowledge Map tab
   - Check outlier slides that don't fit main themes
   - Examine semantic layout visualization
5. **Report**: 
   - Read executive summary and flow narrative
   - Review detected sections
   - Download JSON report or GEXF graph file

## Tips for Best Results

- **Image Quality**: Use clear, high-resolution photos of slides
- **Sequential Order**: Upload images in presentation order for accurate temporal mapping
- **Batch Size**: 
  - Smaller batches (5-10): More stable on slower systems
  - Larger batches (15-20): Faster processing on powerful machines
- **Clustering**:
  - DBSCAN: Auto-detects number of topics, good for unknown content
  - K-Means: Specify exact cluster count if you know the structure

## Troubleshooting

**"No slides processed"**: Ensure VLM backend is running (check Ollama status or API key)

**"Clustering failed"**: Try adjusting eps parameter (DBSCAN) or n_clusters (K-Means)

**"Memory error"**: Reduce batch size or process fewer images at once

**Slow processing**: This is normal for large batches; 300 images may take several minutes

## Next Steps

After analyzing your summit slides:
- Export the knowledge graph to Gephi for advanced visualization
- Use the JSON report for documentation or sharing
- Identify knowledge gaps from outlier slides
- Compare multiple presentations by running separate analyses
