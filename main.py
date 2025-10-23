#!/usr/bin/env python3
"""
Text Embeddings Visualization Demo

This script demonstrates text embeddings from multiple providers (Cohere, OpenAI, Google)
and visualizes them using PCA and clustering analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
import argparse
import os
from datetime import datetime
from dotenv import load_dotenv

# Import embedding providers
import cohere
from openai import OpenAI
import google.generativeai as genai

# Load environment variables
load_dotenv()

# Set up plotting style
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (10, 8)

def get_cohere_embeddings(texts, model="embed-v4.0", input_type="search_document"):
    """Get embeddings from Cohere API"""
    api_key = os.getenv('COHERE_API_KEY')
    if not api_key:
        raise ValueError("COHERE_API_KEY not found in environment variables")
    
    co = cohere.ClientV2(api_key)
    output = co.embed(
        texts=texts, 
        model=model, 
        input_type=input_type, 
        embedding_types=["float"]
    )
    return np.array(output.embeddings.float)

def get_openai_embeddings(texts, model="text-embedding-3-small"):
    """Get embeddings from OpenAI API"""
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in environment variables")
    
    client = OpenAI(api_key=api_key)
    response = client.embeddings.create(input=texts, model=model)
    return np.array([emb.embedding for emb in response.data])

def get_google_embeddings(texts, model="gemini-embedding-001", task_type="retrieval_document"):
    """Get embeddings from Google AI API"""
    api_key = os.getenv('GOOGLE_API_KEY')
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not found in environment variables")
    
    genai.configure(api_key=api_key)
    result = genai.embed_content(
        model=f"models/{model}",
        content=texts,
        task_type=task_type
    )
    return np.array(result['embedding'])

def get_pc(arr, n_components=2):
    """Reduce dimensionality using PCA"""
    pca = PCA(n_components=n_components)
    embeds_transform = pca.fit_transform(arr)
    return embeds_transform

def create_heatmap(embeds_pc, model_name, provider_name, output_dir, n_components=10):
    """Create a heatmap showing correlation between principal components"""
    # Calculate correlation matrix
    corr_matrix = np.corrcoef(embeds_pc.T)
    
    # Create the heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, 
                annot=True, 
                cmap='coolwarm', 
                center=0,
                square=True,
                fmt='.2f',
                cbar_kws={'label': 'Correlation Coefficient'},
                xticklabels=[f'PC{i+1}' for i in range(n_components)],
                yticklabels=[f'PC{i+1}' for i in range(n_components)])
    
    plt.title(f'Principal Components Correlation Heatmap - {provider_name} {model_name}')
    plt.tight_layout()
    
    # Save the heatmap
    filename = f"heatmap_{provider_name.lower()}_{model_name.replace('-', '_')}.png"
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"Heatmap saved as: {filepath}")
    plt.close()

def create_pca_analysis(embeds, model_name, provider_name, output_dir, n_components=10):
    """Create comprehensive PCA analysis including explained variance"""
    # Fit PCA to get explained variance
    pca = PCA(n_components=n_components)
    pca.fit(embeds)
    
    # Create explained variance plot
    plt.figure(figsize=(12, 5))
    
    # Plot 1: Explained variance ratio
    plt.subplot(1, 2, 1)
    plt.bar(range(1, n_components + 1), pca.explained_variance_ratio_)
    plt.xlabel('Principal Component')
    plt.ylabel('Explained Variance Ratio')
    plt.title(f'Explained Variance by PC - {provider_name} {model_name}')
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Cumulative explained variance
    plt.subplot(1, 2, 2)
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    plt.plot(range(1, n_components + 1), cumulative_variance, 'bo-')
    plt.xlabel('Number of Principal Components')
    plt.ylabel('Cumulative Explained Variance')
    plt.title(f'Cumulative Explained Variance - {provider_name} {model_name}')
    plt.grid(True, alpha=0.3)
    
    # Add horizontal line at 0.95 (95% variance)
    plt.axhline(y=0.95, color='r', linestyle='--', alpha=0.7, label='95% Variance')
    plt.legend()
    
    plt.tight_layout()
    
    # Save the analysis
    filename = f"pca_analysis_{provider_name.lower()}_{model_name.replace('-', '_')}.png"
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"PCA analysis saved as: {filepath}")
    plt.close()
    
    # Print variance information
    print(f"Explained variance ratios for {model_name}:")
    for i, var in enumerate(pca.explained_variance_ratio_):
        print(f"  PC{i+1}: {var:.4f} ({var*100:.2f}%)")
    print(f"  Total explained variance: {sum(pca.explained_variance_ratio_):.4f} ({sum(pca.explained_variance_ratio_)*100:.2f}%)")
    print()

def create_similarity_heatmap(embeds, queries, model_name, provider_name, output_dir, max_queries=20):
    """Create a heatmap showing similarity between different queries"""
    # Limit number of queries for visualization
    if len(queries) > max_queries:
        indices = np.random.choice(len(queries), max_queries, replace=False)
        embeds_subset = embeds[indices]
        queries_subset = [queries[i] for i in indices]
    else:
        embeds_subset = embeds
        queries_subset = queries
    
    # Calculate cosine similarity matrix
    similarity_matrix = cosine_similarity(embeds_subset)
    
    # Create the heatmap
    plt.figure(figsize=(12, 10))
    sns.heatmap(similarity_matrix, 
                annot=True, 
                cmap='viridis', 
                center=0.5,
                square=True,
                fmt='.2f',
                cbar_kws={'label': 'Cosine Similarity'},
                xticklabels=[f"Q{i+1}" for i in range(len(queries_subset))],
                yticklabels=[f"Q{i+1}" for i in range(len(queries_subset))])
    
    plt.title(f'Query Similarity Matrix - {provider_name} {model_name}')
    plt.xlabel('Query Index')
    plt.ylabel('Query Index')
    plt.tight_layout()
    
    # Save the similarity heatmap
    filename = f"similarity_{provider_name.lower()}_{model_name.replace('-', '_')}.png"
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"Similarity heatmap saved as: {filepath}")
    plt.close()
    
    # Print some example queries
    print(f"Sample queries for {model_name}:")
    for i, query in enumerate(queries_subset[:5]):
        print(f"  Q{i+1}: {query[:50]}...")
    print()

def visualize_embeddings(df_vis, model_name, provider_name, output_dir):
    """Create scatter plot of embeddings"""
    plt.figure(figsize=(10, 8))
    for intent in df_vis['intent'].unique():
        subset = df_vis[df_vis['intent'] == intent]
        plt.scatter(subset['PC1'], subset['PC2'], label=intent, alpha=0.7, s=60)
    
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.title(f'2D PCA of Embeddings - {provider_name} {model_name}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save the plot instead of showing it
    filename = f"embeddings_{provider_name.lower()}_{model_name.replace('-', '_')}.png"
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"Plot saved as: {filepath}")
    plt.close()

def create_comparison_plot(results_df, output_dir):
    """Create a comparison bar plot of all model performances"""
    plt.figure(figsize=(12, 6))
    bars = plt.bar(range(len(results_df)), results_df['ARI'], 
                   color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD'])
    
    plt.xlabel('Models')
    plt.ylabel('Adjusted Rand Index')
    plt.title('Model Performance Comparison (Higher is Better)')
    plt.xticks(range(len(results_df)), results_df['Model'], rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, ari in zip(bars, results_df['ARI']):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{ari:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'model_comparison.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"Model comparison plot saved as: {filepath}")
    plt.close()

def setup_output_directories():
    """Create output directories with timestamp"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create main output directory
    output_dir = "output"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Create timestamped images directory
    images_dir = os.path.join(output_dir, timestamp)
    if not os.path.exists(images_dir):
        os.makedirs(images_dir)
    
    return output_dir, images_dir, timestamp

def test_provider_models(provider, models, df, intents, output_dir):
    """Test a specific provider's models"""
    results = []
    
    print(f"\n=== Testing {provider} Models ===")
    
    for model in models:
        print(f"Processing {provider} model: {model}")
        
        try:
            # Get embeddings based on provider
            if provider.lower() == 'cohere':
                embeds = get_cohere_embeddings(df['query'].tolist(), model=model)
            elif provider.lower() == 'openai':
                embeds = get_openai_embeddings(df['query'].tolist(), model=model)
            elif provider.lower() == 'google':
                embeds = get_google_embeddings(df['query'].tolist(), model=model)
            else:
                print(f"Unknown provider: {provider}")
                continue
            
            # Create PCA analysis
            create_pca_analysis(embeds, model, provider, output_dir, n_components=10)
            
            # Reduce to 10D for heatmap analysis
            embeds_pc10 = get_pc(embeds, n_components=10)
            
            # Create heatmap
            create_heatmap(embeds_pc10, model, provider, output_dir, n_components=10)
            
            # Create similarity heatmap
            create_similarity_heatmap(embeds, df['query'].tolist(), model, provider, output_dir, max_queries=15)
            
            # Reduce to 2D for visualization
            embeds_pc2 = get_pc(embeds, n_components=2)
            
            # Add to dataframe
            df_vis = pd.DataFrame(embeds_pc2, columns=['PC1', 'PC2'])
            df_vis['intent'] = intents
            
            # Visualize
            visualize_embeddings(df_vis, model, provider, output_dir)
            
            # Clustering and Evaluation
            kmeans = KMeans(n_clusters=3, random_state=30)
            clusters = kmeans.fit_predict(embeds)
            ari = adjusted_rand_score(intents, clusters)
            print(f"Adjusted Rand Index for {model}: {ari}\n")
            
            # Store result
            results.append({
                'Provider': provider,
                'Model': model,
                'ARI': ari
            })
            
        except Exception as e:
            print(f"Error processing {provider} model {model}: {str(e)}")
            continue
    
    return results

def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Text Embeddings Visualization Demo')
    parser.add_argument('--providers', nargs='+', 
                       choices=['cohere', 'openai', 'google', 'all'],
                       default=['cohere'],
                       help='Providers to test (default: cohere)')
    parser.add_argument('--models', nargs='+',
                       help='Specific models to test (if not specified, tests all available models)')
    parser.add_argument('--sample-size', type=float, default=0.1,
                       help='Fraction of dataset to sample (default: 0.1)')
    parser.add_argument('--random-seed', type=int, default=30,
                       help='Random seed for reproducibility (default: 30)')
    
    args = parser.parse_args()
    
    # Handle 'all' providers
    if 'all' in args.providers:
        args.providers = ['cohere', 'openai', 'google']
    
    print("Loading dataset...")
    
    # Load the dataset
    df_orig = pd.read_csv('https://raw.githubusercontent.com/cohere-ai/notebooks/main/notebooks/data/atis_intents_train.csv', 
                         names=['intent','query'])
    
    # Take a sample for illustration
    sample_classes = ['atis_airfare', 'atis_airline', 'atis_ground_service']
    df = df_orig.sample(frac=args.sample_size, random_state=args.random_seed)
    df = df[df.intent.isin(sample_classes)]
    df.reset_index(drop=True, inplace=True)
    
    # Save intents for later use
    intents = df['intent']
    df.drop(columns=['intent'], inplace=True)
    
    print(f"Dataset loaded with {len(df)} samples from {len(sample_classes)} classes")
    print("Sample queries:")
    print(df.head())
    
    # Define models to test
    cohere_models = ['embed-v4.0', 'embed-english-v3.0', 'embed-multilingual-v3.0']
    openai_models = ['text-embedding-3-small', 'text-embedding-3-large', 'text-embedding-ada-002']
    google_models = ['gemini-embedding-001', 'text-embedding-005', 'text-multilingual-embedding-002']
    
    # Override with specific models if provided
    if args.models:
        if 'cohere' in args.providers:
            cohere_models = [m for m in args.models if m in cohere_models]
        if 'openai' in args.providers:
            openai_models = [m for m in args.models if m in openai_models]
        if 'google' in args.providers:
            google_models = [m for m in args.models if m in google_models]
    
    # Setup output directories
    output_dir, images_dir, timestamp = setup_output_directories()
    print(f"Output directory: {images_dir}")
    
    # Store results for comparison
    all_results = []
    
    # Test each provider
    if 'cohere' in args.providers:
        results = test_provider_models('Cohere', cohere_models, df, intents, images_dir)
        all_results.extend(results)
    
    if 'openai' in args.providers:
        results = test_provider_models('OpenAI', openai_models, df, intents, images_dir)
        all_results.extend(results)
    
    if 'google' in args.providers:
        results = test_provider_models('Google', google_models, df, intents, images_dir)
        all_results.extend(results)
    
    # Create results summary
    if all_results:
        print("\n=== Results Summary ===")
        results_df = pd.DataFrame(all_results)
        print(results_df.sort_values('ARI', ascending=False))
        
        # Create comparison plot
        create_comparison_plot(results_df, images_dir)
        
        # Save results to CSV
        csv_path = os.path.join(output_dir, f'embedding_results_{timestamp}.csv')
        results_df.to_csv(csv_path, index=False)
        print(f"Results saved to: {csv_path}")
    
    print(f"\nDemo completed! All outputs saved to: {images_dir}")
    print(f"Timestamp: {timestamp}")

if __name__ == "__main__":
    main() 