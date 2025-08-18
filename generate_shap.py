#!/usr/bin/env python3
"""
SHAP analysis for peptide-plastic binding models.
Focuses on promiscuous (multi-binding), PP-PET selective, and single plastic designs.
"""

import shap
import torch
import numpy as np
import pandas as pd
import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import warnings
from tqdm import tqdm
import os

from PepBD_surrogate import ScoreModel

warnings.filterwarnings('ignore')

class PromiscuousWrapper(torch.nn.Module):
    """Wrapper model that outputs average score across all 5 plastic types.
    
    Includes inverse scaling to return meaningful original-scale outputs.
    """
    
    def __init__(self, models: Dict[str, ScoreModel]):
        super().__init__()
        self.models = models
        self.plastic_types = list(models.keys())
        # Set all models to training mode for SHAP gradient computation
        for model_wrapper in self.models.values():
            model_wrapper.model.train()
        
    def forward(self, x):
        # x shape: (batch_size, 12, 18) - already batched by SHAP
        scores = []
        for plastic_type in self.plastic_types:
            score_norm = self.models[plastic_type].model(x)  # (batch_size, 1) normalized
            # Apply inverse scaling to get original scale for meaningful interpretation
            if self.models[plastic_type].Y_scaler is not None:
                scale = torch.tensor(self.models[plastic_type].Y_scaler.scale_[0], device=x.device, dtype=x.dtype)
                mean = torch.tensor(self.models[plastic_type].Y_scaler.mean_[0], device=x.device, dtype=x.dtype)
                score = score_norm * scale + mean
            else:
                score = score_norm
            scores.append(score)
        result = torch.mean(torch.stack(scores), dim=0)  # (batch_size, 1)
        return result

class PP_PET_Wrapper(torch.nn.Module):
    """Wrapper model that outputs (PP score - PET score).
    
    Includes inverse scaling to return meaningful original-scale differences.
    """
    
    def __init__(self, pp_model: ScoreModel, pet_model: ScoreModel):
        super().__init__()
        self.pp_model = pp_model
        self.pet_model = pet_model
        # Set models to training mode for SHAP gradient computation
        self.pp_model.model.train()
        self.pet_model.model.train()
        
    def forward(self, x):
        # x shape: (batch_size, 12, 18) - already batched by SHAP
        pp_score_norm = self.pp_model.model(x)  # (batch_size, 1) normalized
        pet_score_norm = self.pet_model.model(x)  # (batch_size, 1) normalized
        
        # Apply inverse scaling to get original scale for meaningful interpretation
        if self.pp_model.Y_scaler is not None:
            pp_scale = torch.tensor(self.pp_model.Y_scaler.scale_[0], device=x.device, dtype=x.dtype)
            pp_mean = torch.tensor(self.pp_model.Y_scaler.mean_[0], device=x.device, dtype=x.dtype)
            pp_score = pp_score_norm * pp_scale + pp_mean
        else:
            pp_score = pp_score_norm
            
        if self.pet_model.Y_scaler is not None:
            pet_scale = torch.tensor(self.pet_model.Y_scaler.scale_[0], device=x.device, dtype=x.dtype)
            pet_mean = torch.tensor(self.pet_model.Y_scaler.mean_[0], device=x.device, dtype=x.dtype)
            pet_score = pet_score_norm * pet_scale + pet_mean
        else:
            pet_score = pet_score_norm
            
        result = pp_score - pet_score  # (batch_size, 1)
        return result

class PeptideSHAPGenerator:
    """
    SHAP generator for peptide-plastic binding models.
    
    Uses GradientExplainer by default
    """
    
    def __init__(self, results_dir: str = "shap_results", plastic_type: str = "promiscuous", device: str = "cuda:0", batch_size: int = 32, explainer_type: str = "gradient"):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)
        save_dir = self.results_dir / "explanations" / plastic_type
        save_dir.mkdir(exist_ok=True, parents=True)
        self.save_dir = save_dir
        
        # Amino acid vocabulary
        self.amino_acids = ['A', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 
                           'N', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y']
        
        # Store models and explainers
        self.models = {}  # {plastic_type: ScoreModel}
        self.explainers = {}  # {plastic_type: SHAP explainer}
        self.background_data = None
        self.plastic_backgrounds = {}  # {plastic_type: background_data}
        self.plastic_type = plastic_type
        # Wrapper models
        self.prom_wrapper = None
        self.pp_pet_wrapper = None
        self.device = device
        self.batch_size = batch_size
        self.explainer_type = explainer_type
        
    def _load_trained_models(self, model_paths: Dict[str, str]) -> None:
        """Load trained LSTM models for different plastic types."""
        print("Loading trained LSTM models...")
        
        for plastic_type, model_path in model_paths.items():
            try:
                base_params = {
                'model_type': 'lstm',
                'epochs': 500,
                'learning_rate': 0.001,
                'batch_size': 32,
                'device': self.device
                }
                score_model = ScoreModel(
                    session_name=f"shap_analysis_{plastic_type}",
                    **base_params
                )
                score_model.load_model(model_dir=model_path)
                
                if score_model.model is not None:
                    self.models[plastic_type] = score_model
                    print(f"Loaded {plastic_type} model from {model_path}")
                else:
                    print(f"Failed to load {plastic_type} model from {model_path}")
                    
            except Exception as e:
                print(f"Error loading {plastic_type} model: {str(e)}")
                
        print(f"Successfully loaded {len(self.models)} models: {list(self.models.keys())}")
        
    
    def _prepare_random_background_data(self, n_random: int = 1000) -> None:
        """Prepare random background data for prom and pp-pet analysis."""
        print(f"Generating {n_random} random background sequences...")
        
        # Generate random sequences
        sequences = []
        for _ in range(n_random):
            seq = ''.join(np.random.choice(self.amino_acids, size=12))
            sequences.append(seq)
        
        # Convert to one-hot encoding in the correct shape for score_model (batch, 12, 18)
        self.background_data = self._one_hot_encode_sequences(sequences)
        self.background_data = torch.from_numpy(self.background_data).float().to(self.device)
        print(f"Generated random background data: {self.background_data.shape}")
    
    def _prepare_plastic_background(self, n_samples: int = 1000) -> None:
        """Load plastic-specific background data from training files."""
        print("Loading plastic-specific background data...")
        try:
            # Load training data for this plastic
            plastic_types = ['PP', 'PE', 'PET', 'PVC', 'Nylon']
            assert self.plastic_type in plastic_types, f"Invalid plastic type: {self.plastic_type}. Must be one of {plastic_types}"
            data_path = f"onehot_train_val_test/{self.plastic_type}/X_train.npy"
            if os.path.exists(data_path):
                X_train = np.load(data_path)
                # Sample subset for background
                n_samples = min(n_samples, len(X_train))
                indices = np.random.choice(len(X_train), n_samples, replace=False)
                self.plastic_backgrounds[self.plastic_type] = torch.from_numpy(X_train[indices]).float().to(self.device)
                print(f"Loaded {self.plastic_type} background: {self.plastic_backgrounds[self.plastic_type].shape}")
            else:
                print(f"Warning: No training data found for {self.plastic_type}")
                    
        except Exception as e:
            print(f"Error loading {self.plastic_type} background: {str(e)}")
    
    def initialize_explainers(self, model_paths: Dict[str, str], n_samples: int = 1000) -> None:
        """Initialize SHAP explainers for all models."""
        print("Initializing SHAP explainers...")
        
        # Handle cuDNN for LSTM gradient computation
        # original_cudnn_enabled = None
        # if self.explainer_type in ['deep', 'gradient']:
        #     print(f"Configuring cuDNN for {self.explainer_type} explainer LSTM compatibility...")
        #     original_cudnn_enabled = torch.backends.cudnn.enabled
        #     # For gradient explainer with LSTM, we may need to disable cuDNN for stability
        #     if self.explainer_type == 'gradient':
        #         torch.backends.cudnn.enabled = False
        #         print("Disabled cuDNN for gradient computation stability with LSTM")
        #     else:
        #         torch.backends.cudnn.enabled = False
        # Initialize explainer for promiscuous wrapper
        if self.plastic_type == "promiscuous":
            self._load_trained_models(model_paths)
            required_keys = {'PP', 'PE', 'PET', 'PVC', 'Nylon'}
            if set(self.models.keys()) != required_keys:
                raise AssertionError(f"Need all 5 models for promiscuous analysis, found: {list(self.models.keys())}")
            self._prepare_random_background_data(n_samples)
            self.prom_wrapper = PromiscuousWrapper(self.models)
            explainer = self._create_explainer(self.prom_wrapper, self.background_data)
            self.explainers['promiscuous'] = explainer
            print("Initialized explainer for promiscuous wrapper")
            for plastic_type, score_model in self.models.items():
                explainer = self._create_explainer(score_model.model, self.background_data)
                self.explainers[plastic_type] = explainer
                print(f"Initialized explainer for {plastic_type} with random background")
        # Initialize explainer for PP-PET wrapper
        elif self.plastic_type == "pp_pet_selective":
                self._load_trained_models(model_paths)
                required_keys = {'PP', 'PET'}
                if set(self.models.keys()) != required_keys:
                    raise AssertionError(f"Need PP and PET models for PP-PET analysis, found: {list(self.models.keys())}")
                self._prepare_random_background_data(n_samples)
                self.pp_pet_wrapper = PP_PET_Wrapper(self.models['PP'], self.models['PET'])
                explainer = self._create_explainer(self.pp_pet_wrapper, self.background_data)
                self.explainers['pp_pet'] = explainer
                print("Initialized explainer for PP-PET wrapper")
                for plastic_type, score_model in self.models.items():
                    explainer = self._create_explainer(score_model.model, self.background_data)
                    self.explainers[plastic_type] = explainer
                    print(f"Initialized explainer for {plastic_type} with random background")
        else:
            if self.plastic_type in ('PP', 'PE', 'PET', 'PVC', 'Nylon'):
                self._load_trained_models(model_paths)
                required_keys = {self.plastic_type}
                if set(self.models.keys()) != required_keys:
                    raise AssertionError(f"Need {self.plastic_type} model for {self.plastic_type} analysis, found: {list(self.models.keys())}")
                self._prepare_plastic_background(n_samples)
                explainer = self._create_explainer(self.models[self.plastic_type].model, self.plastic_backgrounds[self.plastic_type])
                self.explainers[self.plastic_type] = explainer 
                print(f"Initialized explainer for {self.plastic_type} with plastic-specific background")
            else:
                raise ValueError(f"Couldn't initialize explainer for {self.plastic_type}")
        
        print(f"Successfully initialized {len(self.explainers)} {self.explainer_type} explainers")
        
        # Restore cuDNN settings if they were changed
        # if original_cudnn_enabled is not None:
        #     torch.backends.cudnn.enabled = original_cudnn_enabled
        #     print(f"Restored cuDNN setting to: {original_cudnn_enabled}")
    
    def _create_explainer(self, model, background_data):
        """Create SHAP explainer with the specified type."""
        # Ensure model is in training mode for gradient computation
        model.train()
        
        if self.explainer_type == 'gradient':
            return shap.GradientExplainer(model, background_data)
        else:
            return shap.DeepExplainer(model, background_data)
    
    def _generate_shap_values_batched(self, explainer, X: torch.Tensor) -> np.ndarray:
        """Generate SHAP values with proper batching to handle memory constraints."""
        X = X.to(self.device)
        n_sequences = X.size(0)
        
        # Ensure model is in training mode right before SHAP computation
        # SHAP GradientExplainer may internally switch models to eval mode
        # Model is stored at explainer.explainer.model for GradientExplainer
        if hasattr(explainer, 'explainer') and hasattr(explainer.explainer, 'model'):
            model = explainer.explainer.model
            model.train()
            # If it's our wrapper, also set internal models to training mode
            if hasattr(model, 'models'):  # PromiscuousWrapper
                for model_wrapper in model.models.values():
                    model_wrapper.model.train()
            elif hasattr(model, 'pp_model'):  # PP_PET_Wrapper
                model.pp_model.model.train()
                model.pet_model.model.train()
        
        if n_sequences <= self.batch_size:
            # Small enough to process in one batch
            return explainer.shap_values(X)
        
        # Process in batches
        all_shap_values = []
        for batch_start in range(0, n_sequences, self.batch_size):
            batch_end = min(batch_start + self.batch_size, n_sequences)
            batch_X = X[batch_start:batch_end]
            
            # Ensure training mode for each batch (SHAP may reset it)
            if hasattr(explainer, 'explainer') and hasattr(explainer.explainer, 'model'):
                model = explainer.explainer.model
                model.train()
                # If it's our wrapper, also set internal models to training mode
                if hasattr(model, 'models'):  # PromiscuousWrapper
                    for model_wrapper in model.models.values():
                        model_wrapper.model.train()
                elif hasattr(model, 'pp_model'):  # PP_PET_Wrapper
                    model.pp_model.model.train()
                    model.pet_model.model.train()
            
            batch_shap = explainer.shap_values(batch_X)
            all_shap_values.append(batch_shap)
        
        # Concatenate results
        return np.concatenate(all_shap_values, axis=0)
    
    def generate_shap_single(self, sequences: List[str], plastic_type: str) -> Dict:
        """Generate SHAP values for single plastic analysis."""
        if plastic_type not in self.explainers:
            raise ValueError(f"No explainer available for {plastic_type}")
        
        print(f"Generating SHAP values for {plastic_type}...")
        
        try:
            # Convert sequences to one-hot
            X = self._one_hot_encode_sequences(sequences)
            X = torch.from_numpy(X).float().requires_grad_(True)
            # Generate SHAP values with batching
            shap_values = self._generate_shap_values_batched(
                self.explainers[plastic_type], X
            )
            
            shap_results = {
                'plastic_type': plastic_type,
                'sequences': sequences,
                'shap_values': shap_values,
            }
            self.save_shap_results(shap_results, f"{plastic_type}.pkl")
            return shap_results
        except Exception as e:
            print(f"Error generating SHAP for {plastic_type}: {str(e)}")
            return {}
    
    def generate_shap_prom(self, sequences: List[str]) -> Dict:
        """Generate SHAP values for promiscuous analysis (average + all 5 plastics)."""
        if 'promiscuous' not in self.explainers:
            raise ValueError("No promiscuous explainer available")
        
        print("Generating SHAP values for promiscuous analysis...")
        
        try:
            # Convert sequences to one-hot
            X = self._one_hot_encode_sequences(sequences)
            X = torch.from_numpy(X).float().requires_grad_(True)
            # Generate SHAP values for average score with batching
            shap_values = self._generate_shap_values_batched(
                self.explainers['promiscuous'], X
            )
            print("Generated SHAP values for average score")
            # Generate SHAP for all 5 individual plastics using random background for fair comparison
            individual_shap = {}
            for plastic_type in self.models.keys():
                individual_shap[plastic_type] = self.generate_shap_single(sequences, plastic_type)
            print("Generated SHAP values for all 5 individual plastics")
            shap_results = {
                'analysis_type': 'promiscuous',
                'sequences': sequences,
                'average_shap_values': shap_values,
                'individual_shap_values': individual_shap,
            }
            self.save_shap_results(shap_results, f"{self.plastic_type}.pkl")
            return shap_results
            
        except Exception as e:
            print(f"Error generating promiscuous SHAP: {str(e)}")
            return {}
    
    def generate_shap_pp_pet(self, sequences: List[str]) -> Dict:
        """Generate SHAP values for PP-PET selective analysis (difference + PP + PET)."""
        if 'pp_pet' not in self.explainers:
            raise ValueError("No PP-PET explainer available")
        
        print("Generating SHAP values for PP-PET selective analysis...")
        
        try:
            # Convert sequences to one-hot
            X = self._one_hot_encode_sequences(sequences)
            X = torch.from_numpy(X).float().requires_grad_(True)
            # Generate SHAP values for difference score with batching
            shap_values = self._generate_shap_values_batched(
                self.explainers['pp_pet'], X
            )
            
            # Generate SHAP for PP and PET individually using random background for fair comparison
            pp_shap = self.generate_shap_single(sequences, 'PP')
            pet_shap = self.generate_shap_single(sequences, 'PET')
            
            shap_results = {
                'analysis_type': 'pp_pet_selective',
                'sequences': sequences,
                'difference_shap_values': shap_values,
                'pp_shap_values': pp_shap,
                'pet_shap_values': pet_shap,    
            }
            self.save_shap_results(shap_results, f"{self.plastic_type}.pkl")
            return shap_results
        except Exception as e:
            print(f"Error generating PP-PET SHAP: {str(e)}")
            return {}
    
    def _one_hot_encode_sequences(self, sequences):
        """Convert sequences to one-hot encoding in the correct format for models."""
        from utils import _onehotencode
        onehot_seqs = []
        for seq in sequences:
            X, _, _ = _onehotencode(seq)
            onehot_seqs.append(X[0])  # X has shape (1, 12, 18), take X[0] to get (12, 18)
        return np.stack(onehot_seqs, axis=0)  # shape: (len(sequences), 12, 18)
    
    def generate_shap_analysis(self, sequences: List[str]) -> Dict:
        """
        Automatically run the appropriate SHAP analysis based on plastic_type.
        
        Args:
            sequences: List of peptide sequences to analyze
            
        Returns:
            Dictionary containing SHAP analysis results
        """
        if self.plastic_type == "promiscuous":
            return self.generate_shap_prom(sequences)
        elif self.plastic_type == "pp_pet_selective":
            return self.generate_shap_pp_pet(sequences)
        elif self.plastic_type in ('PP', 'PE', 'PET', 'PVC', 'Nylon'):
            return self.generate_shap_single(sequences, self.plastic_type)
        else:
            raise ValueError(f"Unknown plastic_type: {self.plastic_type}")

    def save_shap_results(self, shap_results: Dict, filename: str) -> None:
        """Save SHAP results to file."""
        save_path = self.save_dir / filename
        
        try:
            with open(save_path, 'wb') as f:
                pickle.dump(shap_results, f)
            print(f"Saved SHAP results to {save_path}")
        except Exception as e:
            print(f"Error saving SHAP results: {str(e)}")
    
    def load_shap_results(self, filename: str) -> Dict:
        """Load SHAP results from file."""
        load_path = self.save_dir / filename
        
        try:
            with open(load_path, 'rb') as f:
                shap_results = pickle.load(f)
            print(f"Loaded SHAP results from {load_path}")
            return shap_results
        except Exception as e:
            print(f"Error loading SHAP results: {str(e)}")
            return {}
