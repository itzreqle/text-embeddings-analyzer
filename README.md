# Text Embeddings Visualization 

This project demonstrates text embeddings from multiple providers (Cohere, OpenAI, Google) and visualizes them using PCA and clustering analysis.

## Features

- **Multiple Embedding Providers**: Test embeddings from Cohere, OpenAI, and Google
- **Visualization**: 2D PCA plots of embeddings colored by intent
- **Clustering Analysis**: K-means clustering with performance evaluation
- **Model Comparison**: Compare different embedding models using Adjusted Rand Index
- **Export Results**: Save plots and results to files

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set up your API keys in the `.env` file:
```bash
# Copy the example .env file and add your keys
cp .env.example .env
# Edit .env with your actual API keys
```

3. Add your API keys to the `.env` file:
   - `COHERE_API_KEY`: Your Cohere API key
   - `OPENAI_API_KEY`: Your OpenAI API key  
   - `GOOGLE_API_KEY`: Your Google AI API key

## Usage

### Basic Usage
Run the demo script with default settings (Cohere models only):
```bash
python text_embeddings_demo.py
```

### Advanced Usage
Test specific providers:
```bash
# Test all providers
python text_embeddings_demo.py --providers all

# Test specific providers
python text_embeddings_demo.py --providers cohere openai

# Test specific models
python text_embeddings_demo.py --providers cohere --models embed-v4.0 embed-english-v3.0

# Custom dataset sampling
python text_embeddings_demo.py --sample-size 0.2 --random-seed 42
```

### Command Line Arguments
- `--providers`: Choose providers to test (`cohere`, `openai`, `google`, `all`)
- `--models`: Specific models to test (if not specified, tests all available models)
- `--sample-size`: Fraction of dataset to sample (default: 0.1)
- `--random-seed`: Random seed for reproducibility (default: 30)

## Output

The script creates organized output in the `output/` directory:

### Directory Structure
```
output/
├── YYYYMMDD_HHMMSS/          # Timestamped folder for each run
│   ├── pca_analysis_*.png    # PCA variance analysis plots
│   ├── heatmap_*.png         # Principal components correlation matrices
│   ├── similarity_*.png      # Query similarity matrices
│   ├── embeddings_*.png      # 2D PCA scatter plots
│   └── model_comparison.png  # Performance comparison chart
└── embedding_results_YYYYMMDD_HHMMSS.csv  # Detailed results
```

### Generated Files
- **PCA Analysis Plots**: Explained variance and cumulative variance plots for each model
- **Correlation Heatmaps**: Principal components correlation matrices
- **Similarity Heatmaps**: Query-to-query similarity matrices
- **2D PCA Scatter Plots**: Embedding visualizations colored by intent
- **Model Comparison Plot**: Bar chart comparing all model performances
- **Results CSV**: Detailed performance metrics with timestamp
- **Console Output**: Adjusted Rand Index scores and variance information

### Example Outputs

Here are example outputs from different embedding models:

#### Cohere Models (from output/20250812_144139/)

##### Embeddings Visualization
![Cohere Embed v4.0](output/20250812_144139/embeddings_cohere_embed_v4.0.png)
![Cohere English v3.0](output/20250812_144139/embeddings_cohere_embed_english_v3.0.png)
![Cohere Multilingual v3.0](output/20250812_144139/embeddings_cohere_embed_multilingual_v3.0.png)

##### Heatmaps
![Heatmap v4.0](output/20250812_144139/heatmap_cohere_embed_v4.0.png)
![Heatmap English v3.0](output/20250812_144139/heatmap_cohere_embed_english_v3.0.png)
![Heatmap Multilingual v3.0](output/20250812_144139/heatmap_cohere_embed_multilingual_v3.0.png)

##### PCA Analysis
![PCA v4.0](output/20250812_144139/pca_analysis_cohere_embed_v4.0.png)
![PCA English v3.0](output/20250812_144139/pca_analysis_cohere_embed_english_v3.0.png)
![PCA Multilingual v3.0](output/20250812_144139/pca_analysis_cohere_embed_multilingual_v3.0.png)

##### Similarity Analysis
![Similarity v4.0](output/20250812_144139/similarity_cohere_embed_v4.0.png)
![Similarity English v3.0](output/20250812_144139/similarity_cohere_embed_english_v3.0.png)
![Similarity Multilingual v3.0](output/20250812_144139/similarity_cohere_embed_multilingual_v3.0.png)

##### Model Comparison
![Model Comparison](output/20250812_144139/model_comparison.png)

#### Google Models (from output/20250812_144446/)

##### Embeddings Visualization
![Google Gemini](output/20250812_144446/embeddings_google_gemini_embedding_001.png)

##### Heatmap
![Google Gemini Heatmap](output/20250812_144446/heatmap_google_gemini_embedding_001.png)

##### PCA Analysis
![Google Gemini PCA](output/20250812_144446/pca_analysis_google_gemini_embedding_001.png)

##### Similarity Analysis
![Google Gemini Similarity](output/20250812_144446/similarity_google_gemini_embedding_001.png)

##### Model Comparison
![Model Comparison](output/20250812_144446/model_comparison.png)

## Dataset

The script uses the ATIS (Airline Travel Information System) dataset, which contains queries about airline travel with different intents:
- `atis_airfare`: Questions about ticket prices
- `atis_airline`: Questions about airlines
- `atis_ground_service`: Questions about ground transportation

## Models Tested

### Cohere
- `embed-v4.0`
- `embed-english-v3.0`
- `embed-multilingual-v3.0`

### OpenAI
- `text-embedding-3-small`
- `text-embedding-3-large`
- `text-embedding-ada-002`

### Google
- `gemini-embedding-001`
- `text-embedding-005`
- `text-multilingual-embedding-002`

## Performance Metrics

The script evaluates embedding quality using:
- **Adjusted Rand Index (ARI)**: Measures clustering quality compared to true labels
- **PCA Analysis**: Explained variance and dimensionality reduction analysis
- **Correlation Analysis**: Principal components correlation matrices
- **Similarity Analysis**: Query-to-query cosine similarity matrices
- **2D Visualization**: PCA projection to visualize embedding space structure

## Security Notes

- API keys are stored in the `.env` file (not committed to version control)
- The `.env` file is automatically ignored by git
- Never commit your actual API keys to version control

## Technical Notes

- The script uses a non-interactive matplotlib backend to avoid display issues
- All plots are automatically saved as PNG files in timestamped directories
- Results are sorted by ARI score (higher is better)
- Error handling for API failures with graceful continuation
- Reproducible results with configurable random seeds 