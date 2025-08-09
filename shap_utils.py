"""
Utility functions for SHAP analysis of peptide-plastic binding models.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pandas as pd
import numpy as np

def discover_trained_models(base_dir: str = "ScoreModel_Results_onehot", 
                           model_type: str = "lstm") -> Dict[str, Dict[str, str]]:
    """
    Discover all trained models in the results directory.
    
    Parameters:
    - base_dir: Base directory containing model results
    - model_type: Type of model to look for (default: 'lstm')
    
    Returns:
    - Nested dictionary: {session_name: {plastic_type: model_path}}
    """
    discovered_models = {}
    base_path = Path(base_dir)
    
    if not base_path.exists():
        print(f"Base directory {base_dir} not found")
        return discovered_models
    
    for session_dir in base_path.iterdir():
        if not session_dir.is_dir():
            continue
            
        session_models = {}
        
        for model_dir in session_dir.iterdir():
            if not model_dir.is_dir():
                continue
                
            # Check if this looks like a model directory
            model_info_path = model_dir / "Trained_Models" / "model_info.json"
            if not model_info_path.exists():
                continue
                
            try:
                with open(model_info_path, 'r') as f:
                    model_info = json.load(f)
                
                # Check if it's the right model type
                if model_info.get('model_type', '').lower() != model_type.lower():
                    continue
                
                # Try to identify plastic type from directory structure or name
                plastic_type = identify_plastic_type(model_dir, session_dir)
                
                if plastic_type:
                    session_models[plastic_type] = str(model_dir / "Trained_Models")
                    
            except Exception as e:
                print(f"Error reading model info from {model_info_path}: {e}")
                continue
        
        if session_models:
            discovered_models[session_dir.name] = session_models
    
    return discovered_models

def identify_plastic_type(model_dir: Path, session_dir: Path) -> Optional[str]:
    """
    Try to identify the plastic type from directory names or structure.
    
    Parameters:
    - model_dir: Path to the model directory
    - session_dir: Path to the session directory
    
    Returns:
    - Plastic type string or None if not identified
    """
    plastic_types = ['Nylon', 'PVC', 'PET', 'PS', 'PE', 'PP']  # Order matters - longer names first
    
    # Check session directory name with exact pattern matching
    session_name = session_dir.name
    
    # Pattern: exp_onehot_lstm_PLASTIC_l_X_h_Y
    import re
    for plastic in plastic_types:
        pattern = rf".*lstm_{plastic}_l_\d+.*"
        if re.match(pattern, session_name, re.IGNORECASE):
            return plastic
    
    # Fallback: Check for plastic name followed by underscore and digit or end
    for plastic in plastic_types:
        pattern = rf".*_{plastic}(_l_|_\d|$)"
        if re.search(pattern, session_name, re.IGNORECASE):
            return plastic
    
    # Last resort: simple substring check (but this is error-prone)
    session_upper = session_name.upper()
    for plastic in plastic_types:
        if f"_{plastic.upper()}_" in session_upper:
            return plastic
    
    return None

def print_model_discovery_report(discovered_models: Dict[str, Dict[str, str]]) -> None:
    """
    Print a formatted report of discovered models.
    
    Parameters:
    - discovered_models: Dictionary from discover_trained_models()
    """
    print("=== Discovered Trained Models ===")
    
    if not discovered_models:
        print("No trained models found.")
        return
    
    total_models = sum(len(models) for models in discovered_models.values())
    print(f"Found {total_models} trained models across {len(discovered_models)} sessions\n")
    
    for session_name, models in discovered_models.items():
        print(f"Session: {session_name}")
        for plastic_type, model_path in models.items():
            print(f"  {plastic_type}: {model_path}")
        print()

def get_model_paths_for_analysis(session_name: str, 
                                plastic_types: Optional[List[str]] = None,
                                base_dir: str = "ScoreModel_Results_onehot") -> Dict[str, str]:
    """
    Get model paths for a specific analysis.
    
    Parameters:
    - session_name: Name of the training session
    - plastic_types: List of plastic types to include (None for all)
    - base_dir: Base directory containing model results
    
    Returns:
    - Dictionary mapping plastic type to model path
    """
    discovered_models = discover_trained_models(base_dir)
    
    if session_name not in discovered_models:
        print(f"Session '{session_name}' not found.")
        print(f"Available sessions: {list(discovered_models.keys())}")
        return {}
    
    session_models = discovered_models[session_name]
    
    if plastic_types is not None:
        # Filter to requested plastic types
        filtered_models = {}
        for plastic in plastic_types:
            if plastic in session_models:
                filtered_models[plastic] = session_models[plastic]
            else:
                print(f"Warning: {plastic} model not found in session {session_name}")
        return filtered_models
    
    return session_models

def load_example_sequences(source: str = "test", 
                          plastic_type: str = "PP", 
                          n_sequences: int = 50) -> List[str]:
    """
    Load example sequences for SHAP analysis.
    
    Parameters:
    - source: Source of sequences ('test', 'train', 'val', or CSV file path)
    - plastic_type: Plastic type for loading from dataset
    - n_sequences: Number of sequences to load
    
    Returns:
    - List of peptide sequences
    """
    amino_acids = ['A', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 
                  'N', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y']
    
    if source in ['test', 'train', 'val']:
        # Load from preprocessed dataset
        try:
            data_path = f"onehot_train_val_test/{plastic_type}"
            X = np.load(f"{data_path}/X_{source}.npy")
            
            # Sample sequences
            n_available = X.shape[0]
            n_to_load = min(n_sequences, n_available)
            indices = np.random.choice(n_available, n_to_load, replace=False)
            
            sequences = []
            for idx in indices:
                sequence = ""
                for pos in range(X.shape[1]):  # 12 positions
                    aa_idx = np.argmax(X[idx, pos, :])
                    sequence += amino_acids[aa_idx]
                sequences.append(sequence)
                
            return sequences
            
        except Exception as e:
            print(f"Error loading sequences from {source} data: {e}")
            return []
    
    else:
        # Assume it's a file path
        try:
            if source.endswith('.csv'):
                df = pd.read_csv(source)
                # Look for sequence column
                seq_cols = ['Sequence', 'sequence', 'seq', 'peptide', 'Peptide']
                seq_col = None
                for col in seq_cols:
                    if col in df.columns:
                        seq_col = col
                        break
                
                if seq_col:
                    sequences = df[seq_col].dropna().tolist()
                    return sequences[:n_sequences]
                else:
                    print(f"No sequence column found in {source}")
                    return []
            
            else:
                # Text file
                with open(source, 'r') as f:
                    sequences = [line.strip() for line in f if line.strip()]
                return sequences[:n_sequences]
                
        except Exception as e:
            print(f"Error loading sequences from file {source}: {e}")
            return []

def create_sequence_sets_for_analysis() -> Dict[str, List[str]]:
    """
    Create predefined sets of sequences for different types of analysis.
    
    Returns:
    - Dictionary containing different sequence sets
    """
    sequence_sets = {
        'high_binding_examples': [
            # These are example sequences - replace with actual high-binding sequences
            'WWWWWWWWWWWW',  # Highly hydrophobic
            'RRRRRRRRRRR',   # Highly charged
            'AAAAAAAAAAAAA',  # Simple hydrophobic
        ],
        'diverse_examples': [
            'MKHHRIWTAWMW',   # Mixed properties
            'ADEFGHIKLMNQ',   # Diverse amino acids
            'RSTVWYNDCQEG',   # Another diverse set
        ],
        'synthetic_test': [
            # Systematically designed test sequences
            'AAAAAAAAAAAA',   # All alanine
            'WWWWWWWWWWWW',   # All tryptophan
            'RRRRRRRRRRRR',   # All arginine
            'GGGGGGGGGGGG',   # All glycine
        ]
    }
    
    return sequence_sets

def validate_sequences(sequences: List[str]) -> Tuple[List[str], List[str]]:
    """
    Validate peptide sequences and return valid and invalid ones.
    
    Parameters:
    - sequences: List of peptide sequences to validate
    
    Returns:
    - Tuple of (valid_sequences, invalid_sequences)
    """
    valid_amino_acids = set(['A', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 
                            'N', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y'])
    
    valid_sequences = []
    invalid_sequences = []
    
    for seq in sequences:
        seq = seq.strip().upper()
        
        # Check length (should be 12 for your models)
        if len(seq) != 12:
            invalid_sequences.append(f"{seq} (length: {len(seq)})")
            continue
        
        # Check amino acids
        invalid_aas = set(seq) - valid_amino_acids
        if invalid_aas:
            invalid_sequences.append(f"{seq} (invalid AAs: {invalid_aas})")
            continue
        
        valid_sequences.append(seq)
    
    return valid_sequences, invalid_sequences

def summarize_analysis_results(results_dir: str) -> None:
    """
    Print a summary of SHAP analysis results.
    
    Parameters:
    - results_dir: Directory containing SHAP analysis results
    """
    results_path = Path(results_dir)
    
    if not results_path.exists():
        print(f"Results directory {results_dir} not found")
        return
    
    print(f"=== SHAP Analysis Results Summary ===")
    print(f"Results directory: {results_dir}")
    
    # Check for different types of results
    reports_dir = results_path / "reports"
    viz_dir = results_path / "visualizations"
    explanations_dir = results_path / "explanations"
    
    if reports_dir.exists():
        print(f"\nReports ({len(list(reports_dir.glob('*.json')))} files):")
        for report_file in reports_dir.glob('*.json'):
            print(f"  - {report_file.name}")
    
    if viz_dir.exists():
        print(f"\nVisualizations ({len(list(viz_dir.glob('*.png')))} files):")
        for viz_file in viz_dir.glob('*.png'):
            print(f"  - {viz_file.name}")
    
    if explanations_dir.exists():
        print(f"\nSHAP Explanations ({len(list(explanations_dir.glob('*.pkl')))} files):")
        for exp_file in explanations_dir.glob('*.pkl'):
            print(f"  - {exp_file.name}")

if __name__ == "__main__":
    # Demo usage
    print("Discovering trained models...")
    models = discover_trained_models()
    print_model_discovery_report(models)
    
    print("\nExample sequence sets:")
    seq_sets = create_sequence_sets_for_analysis()
    for name, sequences in seq_sets.items():
        print(f"{name}: {len(sequences)} sequences")
        print(f"  Example: {sequences[0]}")
