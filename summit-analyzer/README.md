# Summit Image Analyzer

AI-powered application for analyzing technical summit and conference presentation slides (1-300 images). Uses Vision-Language Models (VLM) to extract content, build knowledge maps, and generate comprehensive reports.

## Features

- **VLM-Powered Analysis**: Extract titles, concepts, formulas, code snippets, and technical terms from slides
- **Knowledge Mapping**: Automatically cluster related slides and visualize semantic relationships
- **Technical Content Focus**: Optimized for lectures, research presentations, and technical summits
- **Batch Processing**: Efficiently handle 1-300 images with configurable batch sizes
- **Multiple VLM Backends**: Support for LLaVA (local), GPT-4V, and Claude Vision
- **Interactive Visualization**: Web-based UI with real-time progress tracking and results exploration

## Architecture

```
summit-analyzer/
├── backend/
│   ├── core_analyzer.py      # Main analysis orchestration
│   ├── vlm_integration.py    # VLM backend implementations
│   └── knowledge_map.py      # Graph construction and clustering
├── frontend/
│   └── app.py                # Streamlit web interface
├── data/                     # Upload storage and outputs
└── utils/                    # Helper functions
```

## Installation

### Prerequisites

- Python 3.9+
- For local LLaVA: Ollama or similar runtime
- For API backends: Valid API keys

### Setup

```bash
cd summit-analyzer

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Quick Start

```bash
# Launch the web interface
streamlit run frontend/app.py
```

The application will open in your browser at `http://localhost:8501`

### Workflow

1. **Upload Images**: Select 1-300 slide images (JPG, PNG, WEBP)
2. **Configure Settings**: Choose VLM backend, batch size, clustering method
3. **Start Analysis**: Monitor real-time progress
4. **Explore Knowledge Map**: View clusters, relationships, and outliers
5. **Generate Report**: Download comprehensive analysis in JSON/GEXF formats

### Programmatic Usage

```python
from backend.core_analyzer import VLMSummitAnalyzer
from backend.knowledge_map import KnowledgeMapBuilder
import asyncio

async def analyze_summit(image_paths):
    # Initialize analyzer
    analyzer = VLMSummitAnalyzer(vlm_model="llava")
    
    # Process images
    slides = await analyzer.process_images(image_paths, batch_size=10)
    
    # Build knowledge map
    builder = KnowledgeMapBuilder()
    builder.add_slides(slides)
    builder.cluster_slides(method="dbscan")
    builder.build_temporal_edges(slides)
    builder.build_semantic_edges(threshold=0.7)
    
    # Generate report
    report = analyzer.generate_report()
    
    return report, builder

# Run analysis
# report, graph = asyncio.run(analyze_summit(["slide1.jpg", "slide2.jpg", ...]))
```

## Configuration

### VLM Backends

| Backend | Type | Setup |
|---------|------|-------|
| LLaVA | Local | Install Ollama: `ollama run llava` |
| GPT-4V | API | Provide OpenAI API key |
| Claude Vision | API | Provide Anthropic API key |

### Clustering Methods

- **DBSCAN**: Density-based, auto-detects number of clusters
- **K-Means**: Partition-based, requires specifying cluster count

## Output Formats

- **JSON Report**: Structured analysis data with all extracted content
- **GEXF Graph**: Network file for visualization in Gephi
- **Interactive UI**: Real-time exploration in the browser

## Example Use Cases

- **Conference Proceedings**: Analyze all slides from a technical track
- **Lecture Series**: Map concepts across multiple class sessions
- **Research Presentations**: Identify key contributions and methodology flow
- **Workshop Materials**: Organize and summarize hands-on session content

## Technical Details

### Slide Content Extraction

The VLM extracts:
- Titles and subtitles
- Key technical concepts
- Mathematical formulas (LaTeX format)
- Code snippets with language detection
- Diagram and chart descriptions
- Research claims and contributions
- Citations and references

### Knowledge Map Construction

1. **Embedding Generation**: Convert slide descriptions to vectors
2. **Clustering**: Group semantically similar slides
3. **Edge Building**: 
   - Temporal edges (presentation order)
   - Semantic edges (content similarity)
4. **Section Detection**: Identify major topic transitions
5. **Outlier Detection**: Find slides that don't fit main themes

## Limitations

- Maximum 300 images per session
- Image quality affects extraction accuracy
- Handwritten content may not be recognized
- Complex multi-column layouts may need manual review

## License

MIT License

## Contributing

Contributions welcome! Areas for improvement:
- Additional VLM backend support
- Enhanced formula recognition
- Better handling of non-Latin scripts
- PDF export functionality
- Real-time collaborative features
