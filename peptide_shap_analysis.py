import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import shap
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import pickle
from typing import Dict, List, Tuple, Optional, Union
import warnings
from tqdm import tqdm
import os

# Import existing modules
from PepBD_surrogate import ScoreModel, LSTMRegressionModel
from utils import ScoreHandlerOneHot
from shap_analysis_methods import SHAPAnalysisMethods

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

class PeptideSHAPAnalyzer:
    """
    SHAP analysis for peptide-plastic binding models.
    Focuses on LSTM models and provides interpretability insights.
    """
    
    def __init__(self, results_dir: str = "shap_results"):
        """
        Initialize the SHAP analyzer.
        
        Parameters:
        - results_dir: Directory to save SHAP analysis results
        """
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)
        (self.results_dir / "explanations").mkdir(exist_ok=True)
        (self.results_dir / "visualizations").mkdir(exist_ok=True)
        (self.results_dir / "reports").mkdir(exist_ok=True)
        
        # Amino acid vocabulary
        self.amino_acids = ['A', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 
                           'N', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y']
        self.aa_to_idx = {aa: idx for idx, aa in enumerate(self.amino_acids)}
        
        # Store loaded models
        self.models = {}
        self.explainers = {}
        self.background_data = None
        
        # Initialize analysis methods
        self.analysis_methods = SHAPAnalysisMethods(self)
        
    def load_trained_models(self, model_paths: Dict[str, str]) -> None:
        """
        Load trained LSTM models for different plastic types.
        
        Parameters:
        - model_paths: Dictionary mapping plastic type to model directory path
                      e.g., {'PP': 'path/to/PP/model', 'PET': 'path/to/PET/model'}
        """
        print("Loading trained LSTM models...")
        
        for plastic_type, model_path in model_paths.items():
            try:
                # Create a ScoreModel instance and load the trained model
                score_model = ScoreModel(
                    session_name=f"shap_analysis_{plastic_type}",
                    model_type="lstm"
                )
                
                # Load the model from the specified directory
                score_model.load_model(model_dir=model_path)
                
                if score_model.model is not None:
                    self.models[plastic_type] = score_model
                    print(f"Loaded {plastic_type} model from {model_path}")
                else:
                    print(f"Failed to load {plastic_type} model from {model_path}")
                    
            except Exception as e:
                print(f"Error loading {plastic_type} model: {str(e)}")
                
        print(f"Successfully loaded {len(self.models)} models: {list(self.models.keys())}")
    
    def prepare_background_data(self, plastic_type: str = "PP", n_background: int = 100) -> None:
        """
        Prepare background data for SHAP analysis using training data.
        
        Parameters:
        - plastic_type: Plastic type to use for background data
        - n_background: Number of background samples
        """
        print(f"Preparing background data using {plastic_type} training data...")
        
        # Load training data
        data_path = f"onehot_train_val_test/{plastic_type}"
        
        try:
            X_train = np.load(f"{data_path}/X_train.npy")
            
            # Sample background data
            n_samples = min(n_background, X_train.shape[0])
            indices = np.random.choice(X_train.shape[0], n_samples, replace=False)
            self.background_data = X_train[indices]
            
            print(f"Prepared background data: {self.background_data.shape}")
            
        except Exception as e:
            print(f"Error loading background data: {str(e)}")
            # Create synthetic background data as fallback
            self.background_data = np.random.rand(n_background, 12, 18)
            print(f"Created synthetic background data: {self.background_data.shape}")
    
    def _create_model_wrapper(self, score_model: ScoreModel):
        """
        Create a wrapper for ScoreModel that's compatible with SHAP.
        """
        class ModelWrapper(nn.Module):
            def __init__(self, score_model):
                super().__init__()
                self.score_model = score_model
                
            def forward(self, x):
                # Ensure input is the right shape and type
                if isinstance(x, np.ndarray):
                    x = torch.tensor(x, dtype=torch.float32)
                
                # Use the predict method from ScoreModel
                with torch.no_grad():
                    predictions = []
                    for i in range(x.shape[0]):
                        # Get prediction for single sample
                        sample = x[i:i+1].cpu().numpy()
                        pred = self.score_model.predict(sample)[0]
                        predictions.append(pred)
                    
                return torch.tensor(predictions, dtype=torch.float32).unsqueeze(1)
        
        return ModelWrapper(score_model)
    
    def initialize_explainers(self) -> None:
        """
        Initialize SHAP DeepExplainer for each loaded model.
        """
        if self.background_data is None:
            print("Background data not prepared. Call prepare_background_data() first.")
            return
            
        print("Initializing SHAP explainers...")
        
        for plastic_type, score_model in self.models.items():
            try:
                # Create model wrapper
                model_wrapper = self._create_model_wrapper(score_model)
                
                # Convert background data to tensor
                background_tensor = torch.tensor(self.background_data, dtype=torch.float32)
                
                # Initialize SHAP explainer
                explainer = shap.DeepExplainer(model_wrapper, background_tensor)
                self.explainers[plastic_type] = explainer
                
                print(f"Initialized SHAP explainer for {plastic_type}")
                
            except Exception as e:
                print(f"Error initializing explainer for {plastic_type}: {str(e)}")
                
        print(f"Successfully initialized {len(self.explainers)} explainers")
    
    def peptide_to_onehot(self, peptide_sequence: str) -> np.ndarray:
        """
        Convert peptide sequence to one-hot encoding.
        
        Parameters:
        - peptide_sequence: String of amino acids (e.g., "MKHHRIWTAWMW")
        
        Returns:
        - One-hot encoded array of shape (1, seq_len, n_amino_acids)
        """
        seq_len = len(peptide_sequence)
        n_aa = len(self.amino_acids)
        
        onehot = np.zeros((1, seq_len, n_aa))
        
        for i, aa in enumerate(peptide_sequence):
            if aa in self.aa_to_idx:
                onehot[0, i, self.aa_to_idx[aa]] = 1
            else:
                print(f"Warning: Unknown amino acid '{aa}' in sequence")
                
        return onehot
    
    def sequences_to_onehot(self, sequences: List[str]) -> np.ndarray:
        """
        Convert list of peptide sequences to one-hot encoding.
        
        Parameters:
        - sequences: List of peptide sequences
        
        Returns:
        - One-hot encoded array of shape (n_sequences, seq_len, n_amino_acids)
        """
        if not sequences:
            return np.array([])
            
        seq_len = len(sequences[0])
        n_aa = len(self.amino_acids)
        n_seq = len(sequences)
        
        onehot = np.zeros((n_seq, seq_len, n_aa))
        
        for seq_idx, sequence in enumerate(sequences):
            for pos_idx, aa in enumerate(sequence):
                if aa in self.aa_to_idx:
                    onehot[seq_idx, pos_idx, self.aa_to_idx[aa]] = 1
                else:
                    print(f"Warning: Unknown amino acid '{aa}' at position {pos_idx} in sequence {seq_idx}")
                    
        return onehot
    
    def generate_shap_values(self, sequences: List[str], plastic_types: Optional[List[str]] = None) -> Dict:
        """
        Generate SHAP values for given sequences across specified plastic types.
        
        Parameters:
        - sequences: List of peptide sequences to analyze
        - plastic_types: List of plastic types to analyze (if None, use all loaded models)
        
        Returns:
        - Dictionary containing SHAP values for each plastic type
        """
        if plastic_types is None:
            plastic_types = list(self.explainers.keys())
            
        print(f"Generating SHAP values for {len(sequences)} sequences across {len(plastic_types)} models...")
        
        # Convert sequences to one-hot encoding
        X = self.sequences_to_onehot(sequences)
        X_tensor = torch.tensor(X, dtype=torch.float32)
        
        shap_results = {}
        
        for plastic_type in plastic_types:
            if plastic_type not in self.explainers:
                print(f"Warning: No explainer available for {plastic_type}")
                continue
                
            try:
                print(f"Computing SHAP values for {plastic_type}...")
                explainer = self.explainers[plastic_type]
                
                # Generate SHAP values
                shap_values = explainer.shap_values(X_tensor)
                
                # Store results
                shap_results[plastic_type] = {
                    'shap_values': shap_values,
                    'sequences': sequences,
                    'predictions': self._get_predictions(X, plastic_type)
                }
                
                print(f"✓ Generated SHAP values for {plastic_type}: {shap_values.shape}")
                
            except Exception as e:
                print(f"✗ Error generating SHAP values for {plastic_type}: {str(e)}")
                
        return shap_results
    
    def _get_predictions(self, X: np.ndarray, plastic_type: str) -> np.ndarray:
        """Get model predictions for sequences."""
        try:
            model = self.models[plastic_type]
            predictions = []
            
            for i in range(X.shape[0]):
                pred = model.predict(X[i:i+1])[0]
                predictions.append(pred)
                
            return np.array(predictions)
            
        except Exception as e:
            print(f"Error getting predictions for {plastic_type}: {str(e)}")
            return np.array([])
    
    def save_shap_results(self, shap_results: Dict, filename: str) -> None:
        """
        Save SHAP results to file.
        
        Parameters:
        - shap_results: Dictionary containing SHAP analysis results
        - filename: Name of the file to save results
        """
        save_path = self.results_dir / "explanations" / f"{filename}.pkl"
        
        with open(save_path, 'wb') as f:
            pickle.dump(shap_results, f)
            
        print(f"✓ Saved SHAP results to {save_path}")
    
    def load_shap_results(self, filename: str) -> Dict:
        """
        Load SHAP results from file.
        
        Parameters:
        - filename: Name of the file to load results from
        
        Returns:
        - Dictionary containing SHAP analysis results
        """
        load_path = self.results_dir / "explanations" / f"{filename}.pkl"
        
        try:
            with open(load_path, 'rb') as f:
                shap_results = pickle.load(f)
            print(f"✓ Loaded SHAP results from {load_path}")
            return shap_results
            
        except Exception as e:
            print(f"✗ Error loading SHAP results: {str(e)}")
            return {}
    
    # Analysis methods
    def analyze_position_importance(self, shap_results: Dict, save_plots: bool = True) -> Dict:
        """Analyze position-level importance. Delegates to analysis methods."""
        return self.analysis_methods.analyze_position_importance(shap_results, save_plots)
    
    def analyze_amino_acid_contributions(self, shap_results: Dict, save_plots: bool = True) -> Dict:
        """Analyze amino acid-level contributions. Delegates to analysis methods."""
        return self.analysis_methods.analyze_amino_acid_contributions(shap_results, save_plots)
    
    def analyze_cross_plastic_comparison(self, shap_results: Dict, 
                                       focus_on_selectivity: bool = True,
                                       save_plots: bool = True) -> Dict:
        """Analyze cross-plastic comparisons. Delegates to analysis methods."""
        return self.analysis_methods.analyze_cross_plastic_comparison(
            shap_results, focus_on_selectivity, save_plots
        )
    
    def discover_sequence_motifs(self, shap_results: Dict, 
                               top_k_sequences: int = 50,
                               motif_length: int = 3,
                               save_plots: bool = True) -> Dict:
        """Discover sequence motifs. Delegates to analysis methods."""
        return self.analysis_methods.discover_sequence_motifs(
            shap_results, top_k_sequences, motif_length, save_plots
        )
    
    def run_complete_analysis(self, sequences: List[str], 
                            plastic_types: Optional[List[str]] = None,
                            save_results: bool = True) -> Dict:
        """
        Run complete SHAP analysis pipeline.
        
        Parameters:
        - sequences: List of peptide sequences to analyze
        - plastic_types: List of plastic types to analyze (if None, use all loaded models)
        - save_results: Whether to save intermediate results
        
        Returns:
        - Dictionary containing all analysis results
        """
        print("=== Running Complete SHAP Analysis Pipeline ===")
        
        # Generate SHAP values
        print("\n1. Generating SHAP values...")
        shap_results = self.generate_shap_values(sequences, plastic_types)
        
        if save_results:
            self.save_shap_results(shap_results, "complete_analysis_shap_values")
        
        # Run all analyses
        all_results = {'shap_values': shap_results}
        
        print("\n2. Analyzing position-level importance...")
        position_results = self.analyze_position_importance(shap_results)
        all_results['position_importance'] = position_results
        
        print("\n3. Analyzing amino acid contributions...")
        aa_results = self.analyze_amino_acid_contributions(shap_results)
        all_results['amino_acid_contributions'] = aa_results
        
        print("\n4. Analyzing cross-plastic comparisons...")
        cross_plastic_results = self.analyze_cross_plastic_comparison(shap_results)
        all_results['cross_plastic_comparison'] = cross_plastic_results
        
        print("\n5. Discovering sequence motifs...")
        motif_results = self.discover_sequence_motifs(shap_results)
        all_results['sequence_motifs'] = motif_results
        
        if save_results:
            # Save complete results
            save_path = self.results_dir / "reports" / "complete_analysis_summary.json"
            
            # Convert numpy arrays to lists for JSON serialization
            def convert_numpy(obj):
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, dict):
                    return {key: convert_numpy(value) for key, value in obj.items()}
                elif isinstance(obj, list):
                    return [convert_numpy(item) for item in obj]
                else:
                    return obj
            
            # Save summary (excluding large SHAP arrays)
            summary = {
                'analysis_summary': {
                    'n_sequences_analyzed': len(sequences),
                    'plastic_types_analyzed': list(shap_results.keys()) if shap_results else [],
                    'analyses_completed': ['position_importance', 'amino_acid_contributions', 
                                         'cross_plastic_comparison', 'sequence_motifs']
                },
                'position_importance': position_results,
                'amino_acid_contributions': aa_results,
                'cross_plastic_comparison': cross_plastic_results,
                'sequence_motifs': motif_results
            }
            
            with open(save_path, 'w') as f:
                json.dump(convert_numpy(summary), f, indent=2)
            
            print(f"\n✓ Saved complete analysis summary to {save_path}")
        
        print("\n=== SHAP Analysis Pipeline Complete ===")
        return all_results

if __name__ == "__main__":
    # Example usage
    analyzer = PeptideSHAPAnalyzer()
    
    model_paths = {
        'PP': 'ScoreModel_Results_onehot/your_session/PP_model_dir',
        'PET': 'ScoreModel_Results_onehot/your_session/PET_model_dir'
    }
    
    # Load models and prepare for analysis
    # analyzer.load_trained_models(model_paths)
    # analyzer.prepare_background_data()
    # analyzer.initialize_explainers()
    
    print("SHAP analyzer initialized. Use the methods to perform analysis.")
