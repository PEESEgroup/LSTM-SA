#!/usr/bin/env python3
"""
Script to run SHAP analysis on trained LSTM models for peptide-plastic binding.

This script provides easy-to-use interfaces for running SHAP analysis on your
trained models. It can analyze different types of sequences and plastic combinations.

Usage examples:
    # Analyze specific sequences across all plastic types
    python run_shap_analysis.py --sequences "MKHHRIWTAWMW,ARNDCQEGHILK" --all-plastics
    
    # Analyze PP vs PET selectivity
    python run_shap_analysis.py --sequences-file my_sequences.txt --pp-pet-analysis
    
    # Analyze optimized sequences from simulated annealing
    python run_shap_analysis.py --sa-results-dir "simulated_annealing/Results/session_name"
    
    # Run complete analysis on test sequences
    python run_shap_analysis.py --test-sequences --plastic-types PP,PET,PE --complete-analysis
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional
import json

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from peptide_shap_analysis import PeptideSHAPAnalyzer
from utils import ScoreHandlerOneHot

def find_trained_models(base_dir: str = "ScoreModel_Results_onehot") -> Dict[str, str]:
    """
    Automatically find trained LSTM models in the results directory.
    
    Parameters:
    - base_dir: Base directory containing model results
    
    Returns:
    - Dictionary mapping plastic type to model directory
    """
    model_paths = {}
    base_path = Path(base_dir)
    
    if not base_path.exists():
        print(f"Warning: Results directory {base_dir} not found")
        return model_paths
    
    # Look for model directories
    for session_dir in base_path.iterdir():
        if session_dir.is_dir():
            for model_dir in session_dir.iterdir():
                if model_dir.is_dir() and "lstm" in model_dir.name.lower():
                    # Try to identify plastic type from directory name
                    for plastic in ['PP', 'PET', 'PE', 'PVC', 'Nylon']:
                        if plastic.lower() in model_dir.name.lower():
                            model_info_path = model_dir / "Trained_Models" / "model_info.json"
                            if model_info_path.exists():
                                model_paths[plastic] = str(model_dir / "Trained_Models")
                                break
    
    return model_paths

def load_sequences_from_file(filepath: str) -> List[str]:
    """Load peptide sequences from file (one per line or CSV)."""
    sequences = []
    filepath = Path(filepath)
    
    try:
        if filepath.suffix.lower() == '.csv':
            df = pd.read_csv(filepath)
            # Look for common column names
            seq_col = None
            for col in ['Sequence', 'sequence', 'seq', 'peptide', 'Peptide']:
                if col in df.columns:
                    seq_col = col
                    break
            
            if seq_col:
                sequences = df[seq_col].dropna().tolist()
            else:
                print(f"Warning: Could not find sequence column in {filepath}")
                print(f"Available columns: {list(df.columns)}")
                
        else:
            # Assume text file with one sequence per line
            with open(filepath, 'r') as f:
                sequences = [line.strip() for line in f if line.strip()]
                
    except Exception as e:
        print(f"Error loading sequences from {filepath}: {str(e)}")
        
    return sequences

def get_test_sequences(plastic_type: str = "PP", n_sequences: int = 100) -> List[str]:
    """
    Load test sequences from the processed data.
    
    Parameters:
    - plastic_type: Plastic type to load test data from
    - n_sequences: Number of sequences to sample
    
    Returns:
    - List of peptide sequences
    """
    try:
        # Load test data
        data_path = f"onehot_train_val_test/{plastic_type}"
        X_test = np.load(f"{data_path}/X_test.npy")
        
        # Convert one-hot back to sequences
        amino_acids = ['A', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 
                      'N', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y']
        
        sequences = []
        n_samples = min(n_sequences, X_test.shape[0])
        
        for i in range(n_samples):
            sequence = ""
            for pos in range(X_test.shape[1]):  # 12 positions
                aa_idx = np.argmax(X_test[i, pos, :])
                sequence += amino_acids[aa_idx]
            sequences.append(sequence)
            
        return sequences
        
    except Exception as e:
        print(f"Error loading test sequences: {str(e)}")
        return []

def load_sa_sequences(sa_results_dir: str) -> List[str]:
    """
    Load optimized sequences from simulated annealing results.
    
    Parameters:
    - sa_results_dir: Directory containing SA results
    
    Returns:
    - List of optimized peptide sequences
    """
    sequences = []
    sa_path = Path(sa_results_dir)
    
    try:
        # Look for trajectory files or final results
        for file_path in sa_path.glob("**/*trajectory*.csv"):
            df = pd.read_csv(file_path)
            if 'sequence' in df.columns:
                sequences.extend(df['sequence'].dropna().tolist())
        
        # Look for best sequences files
        for file_path in sa_path.glob("**/*best*.csv"):
            df = pd.read_csv(file_path)
            if 'sequence' in df.columns:
                sequences.extend(df['sequence'].dropna().tolist())
                
        # Remove duplicates while preserving order
        seen = set()
        unique_sequences = []
        for seq in sequences:
            if seq not in seen:
                seen.add(seq)
                unique_sequences.append(seq)
                
        return unique_sequences
        
    except Exception as e:
        print(f"Error loading SA sequences: {str(e)}")
        return []

def main():
    parser = argparse.ArgumentParser(description="Run SHAP analysis on peptide-plastic binding models")
    
    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--sequences", type=str, 
                           help="Comma-separated list of peptide sequences")
    input_group.add_argument("--sequences-file", type=str,
                           help="File containing peptide sequences (CSV or text)")
    input_group.add_argument("--test-sequences", action="store_true",
                           help="Use test sequences from the dataset")
    input_group.add_argument("--sa-results-dir", type=str,
                           help="Directory containing simulated annealing results")
    
    # Model options
    parser.add_argument("--model-dir", type=str, default="ScoreModel_Results_onehot",
                       help="Base directory containing trained models")
    parser.add_argument("--plastic-types", type=str,
                       help="Comma-separated list of plastic types (PP,PET,PE,PVC,Nylon)")
    
    # Analysis options
    parser.add_argument("--all-plastics", action="store_true",
                       help="Analyze all available plastic types")
    parser.add_argument("--pp-pet-analysis", action="store_true",
                       help="Focus on PP vs PET selectivity analysis")
    parser.add_argument("--complete-analysis", action="store_true",
                       help="Run complete SHAP analysis pipeline")
    
    # Parameters
    parser.add_argument("--n-sequences", type=int, default=100,
                       help="Number of sequences to analyze (for test-sequences)")
    parser.add_argument("--n-background", type=int, default=100,
                       help="Number of background samples for SHAP")
    parser.add_argument("--output-dir", type=str, default="shap_results",
                       help="Output directory for results")
    parser.add_argument("--session-name", type=str, default="default",
                       help="Session name for organizing results")
    
    args = parser.parse_args()
    
    print("=== SHAP Analysis for Peptide-Plastic Binding ===")
    
    # Load sequences
    sequences = []
    if args.sequences:
        sequences = [seq.strip() for seq in args.sequences.split(',')]
    elif args.sequences_file:
        sequences = load_sequences_from_file(args.sequences_file)
    elif args.test_sequences:
        sequences = get_test_sequences(n_sequences=args.n_sequences)
    elif args.sa_results_dir:
        sequences = load_sa_sequences(args.sa_results_dir)
    
    if not sequences:
        print("Error: No sequences loaded. Please check your input.")
        return
    
    print(f"Loaded {len(sequences)} sequences for analysis")
    print(f"Example sequences: {sequences[:3]}...")
    
    # Find trained models
    print("\nFinding trained models...")
    model_paths = find_trained_models(args.model_dir)
    
    if not model_paths:
        print(f"Error: No trained LSTM models found in {args.model_dir}")
        print("Please ensure you have trained models with 'lstm' in the directory name")
        return
    
    print(f"Found models for: {list(model_paths.keys())}")
    
    # Filter plastic types if specified
    if args.plastic_types:
        requested_plastics = [p.strip() for p in args.plastic_types.split(',')]
        model_paths = {p: path for p, path in model_paths.items() if p in requested_plastics}
    elif args.pp_pet_analysis:
        model_paths = {p: path for p, path in model_paths.items() if p in ['PP', 'PET']}
        if len(model_paths) < 2:
            print("Error: PP-PET analysis requires both PP and PET models")
            return
    
    if not model_paths:
        print("Error: No models available for the requested plastic types")
        return
    
    # Initialize SHAP analyzer
    output_dir = f"{args.output_dir}/{args.session_name}"
    analyzer = PeptideSHAPAnalyzer(results_dir=output_dir)
    
    # Load models
    print("\nLoading trained models...")
    analyzer.load_trained_models(model_paths)
    
    if not analyzer.models:
        print("Error: Failed to load any models")
        return
    
    # Prepare background data
    print("\nPreparing background data...")
    primary_plastic = list(analyzer.models.keys())[0]
    analyzer.prepare_background_data(plastic_type=primary_plastic, n_background=args.n_background)
    
    # Initialize explainers
    print("\nInitializing SHAP explainers...")
    analyzer.initialize_explainers()
    
    if not analyzer.explainers:
        print("Error: Failed to initialize SHAP explainers")
        return
    
    # Run analysis
    if args.complete_analysis:
        print("\nRunning complete SHAP analysis...")
        results = analyzer.run_complete_analysis(sequences)
    else:
        # Run basic analysis
        print("\nGenerating SHAP values...")
        shap_results = analyzer.generate_shap_values(sequences)
        
        print("\nRunning selected analyses...")
        results = {'shap_values': shap_results}
        
        # Position analysis
        print("- Position importance analysis...")
        results['position_importance'] = analyzer.analyze_position_importance(shap_results)
        
        # Amino acid analysis
        print("- Amino acid contribution analysis...")
        results['amino_acid_contributions'] = analyzer.analyze_amino_acid_contributions(shap_results)
        
        # Cross-plastic analysis if multiple models
        if len(analyzer.models) > 1:
            print("- Cross-plastic comparison...")
            results['cross_plastic_comparison'] = analyzer.analyze_cross_plastic_comparison(shap_results)
        
        # Motif discovery
        print("- Sequence motif discovery...")
        results['sequence_motifs'] = analyzer.discover_sequence_motifs(shap_results)
    
    # Print summary
    print("\n=== Analysis Summary ===")
    print(f"Sequences analyzed: {len(sequences)}")
    print(f"Plastic types: {list(analyzer.models.keys())}")
    print(f"Results saved to: {output_dir}")
    
    # Highlight key findings
    if 'position_importance' in results:
        print("\nKey Position Findings:")
        for plastic_type, pos_data in results['position_importance'].items():
            mean_importance = pos_data['mean_importance']
            top_pos = np.argmax(mean_importance) + 1  # Convert to 1-indexed
            print(f"  {plastic_type}: Most important position is {top_pos}")
    
    if 'cross_plastic_comparison' in results and 'selectivity_patterns' in results['cross_plastic_comparison']:
        if 'PP_PET' in results['cross_plastic_comparison']['selectivity_patterns']:
            print("\nPP vs PET Selectivity:")
            pp_pet_data = results['cross_plastic_comparison']['selectivity_patterns']['PP_PET']
            pp_favoring = pp_pet_data.get('pp_favoring_aas', {})
            pet_favoring = pp_pet_data.get('pet_favoring_aas', {})
            
            if pp_favoring:
                top_pp_aa = max(pp_favoring.items(), key=lambda x: x[1])
                print(f"  Strongest PP-favoring amino acid: {top_pp_aa[0]}")
            
            if pet_favoring:
                top_pet_aa = min(pet_favoring.items(), key=lambda x: x[1])
                print(f"  Strongest PET-favoring amino acid: {top_pet_aa[0]}")
    
    print(f"\nDetailed results and visualizations saved in: {output_dir}")
    print("Check the 'visualizations' directory for plots and 'reports' for detailed data.")

if __name__ == "__main__":
    main()
