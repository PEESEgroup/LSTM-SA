# Jupyter Notebook Implementation Guide for SHAP Analysis

This document outlines what needs to be implemented in the Jupyter notebook to run the SHAP analysis for your peptide design project.

## Overview

The notebook will orchestrate the SHAP analysis workflow for:
1. **Promiscuous (multi-binding) peptides** - designed to bind to all plastic types
2. **PP-PET selective peptides** - designed to bind preferentially to PP over PET
3. **Single plastic binding peptides** - designed for specific plastic types

## Required Files Structure

```
LSTM-SA/
├── peptide_shap_analysis.py          # Main SHAP analyzer class
├── shap_analysis_methods.py          # Analysis methods for different design types
├── generate_shap_values.py           # Script to generate SHAP values
├── sequences_to_analyze/             # Folder for sequence CSV files
│   ├── promiscuous_sequences.csv     # Multi-binding peptide sequences
│   ├── pp_pet_selective_sequences.csv # PP-PET selective sequences
│   └── single_plastic_sequences.csv  # Single plastic sequences
├── shap_results/                     # Output folder for all results
│   ├── explanations/                 # Raw SHAP values
│   ├── visualizations/               # Plots and heatmaps
│   └── reports/                      # JSON results and summaries
└── SHAP_analysis_notebook.ipynb     # Your Jupyter notebook (to be created)
```

## Jupyter Notebook Implementation Steps

### 1. Setup and Imports
```python
# Import required libraries
import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath('.')))

# Import SHAP analysis modules
from peptide_shap_analysis import PeptideSHAPAnalyzer
```

### 2. Configuration Section
```python
# Configuration - UPDATE THESE PATHS TO MATCH YOUR SYSTEM
MODEL_PATHS = {
    'PP': 'ScoreModel_Results_onehot/exp_onehot_lstm_PP_l_2_h_256/model_type-lstm_epochs-500_learning_rate-0.001_batch_size-32_n_samples-346789_early_stopping_patience-10/Trained_Models',
    'PE': 'ScoreModel_Results_onehot/exp_onehot_lstm_PE_l_2_h_256/model_type-lstm_epochs-500_learning_rate-0.001_batch_size-32_n_samples-572406_early_stopping_patience-10/Trained_Models',
    'PET': 'ScoreModel_Results_onehot/exp_onehot_lstm_PET_l_2_h_256/model_type-lstm_epochs-500_learning_rate-0.001_batch_size-32_n_samples-353581_early_stopping_patience-10/Trained_Models',
    'PVC': 'ScoreModel_Results_onehot/exp_onehot_lstm_PVC_l_2_h_256/model_type-lstm_epochs-500_learning_rate-0.001_batch_size-32_n_samples-166886_early_stopping_patience-10/Trained_Models',
    'Nylon': 'ScoreModel_Results_onehot/exp_onehot_lstm_Nylon_l_2_h_256/model_type-lstm_epochs-500_learning_rate-0.001_batch_size-32_n_samples-114091_early_stopping_patience-10/Trained_Models'
}

# Sequence files to analyze
SEQUENCE_FILES = {
    'promiscuous': 'sequences_to_analyze/promiscuous_sequences.csv',
    'pp_pet_selective': 'sequences_to_analyze/pp_pet_selective_sequences.csv',
    'single_plastic': 'sequences_to_analyze/single_plastic_sequences.csv'
}

# Output directory
RESULTS_DIR = 'shap_results'
```

### 3. Helper Functions
```python
def load_sequences_from_csv(csv_path: str) -> list:
    """Load peptide sequences from CSV file."""
    try:
        df = pd.read_csv(csv_path)
        # Look for sequence column
        seq_cols = ['Sequence', 'sequence', 'seq', 'peptide', 'Peptide']
        seq_col = None
        for col in seq_cols:
            if col in df.columns:
                seq_col = col
                break
        
        if seq_col is None:
            print(f"Error: No sequence column found in {csv_path}")
            print(f"Available columns: {list(df.columns)}")
            return []
        
        sequences = df[seq_col].dropna().tolist()
        print(f"Loaded {len(sequences)} sequences from {csv_path}")
        return sequences
        
    except Exception as e:
        print(f"Error loading sequences from {csv_path}: {e}")
        return []

def validate_sequences(sequences: list) -> list:
    """Validate peptide sequences (12 amino acids, valid AAs)."""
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
    
    if invalid_sequences:
        print(f"Warning: {len(invalid_sequences)} invalid sequences found:")
        for seq in invalid_sequences[:5]:  # Show first 5
            print(f"  {seq}")
        if len(invalid_sequences) > 5:
            print(f"  ... and {len(invalid_sequences) - 5} more")
    
    return valid_sequences
```

### 4. Initialize SHAP Analyzer
```python
def initialize_analyzer():
    """Initialize the SHAP analyzer with trained models."""
    print("=== Initializing SHAP Analyzer ===")
    
    # Create analyzer
    analyzer = PeptideSHAPAnalyzer(results_dir=RESULTS_DIR)
    
    # Load trained models
    print("\nLoading trained LSTM models...")
    analyzer.load_trained_models(MODEL_PATHS)
    
    # Prepare background data
    print("\nPreparing background data...")
    analyzer.prepare_background_data(plastic_type="PP", n_background=100)
    
    # Initialize SHAP explainers
    print("\nInitializing SHAP explainers...")
    analyzer.initialize_explainers()
    
    print("✓ SHAP analyzer initialized successfully!")
    return analyzer
```

### 5. Analysis Functions for Each Design Type

#### Promiscuous (Multi-binding) Analysis
```python
def analyze_promiscuous_designs(analyzer, sequences: list):
    """Analyze promiscuous (multi-binding) peptide designs."""
    print("\n=== PROMISCUOUS DESIGN ANALYSIS ===")
    
    # Set design type
    analyzer.set_design_types(['promiscuous'])
    
    # Run analysis
    results = analyzer.run_design_specific_analysis(sequences, 'promiscuous')
    
    # Display key findings
    print("\nKey Findings:")
    
    # Position importance
    if 'position_importance' in results:
        pos_results = results['position_importance']
        for plastic, data in pos_results.items():
            top_pos = max(range(len(data['mean_importance'])), 
                         key=lambda i: data['mean_importance'][i])
            print(f"  {plastic}: Most important position is {top_pos + 1}")
    
    # Multi-binding patterns
    if 'promiscuous_specific' in results:
        prom_results = results['promiscuous_specific']
        conserved_pos = [p + 1 for p in prom_results['conserved_positions']]
        variable_pos = [p + 1 for p in prom_results['variable_positions']]
        print(f"  Conserved positions (important for all plastics): {conserved_pos}")
        print(f"  Variable positions (plastic-specific): {variable_pos}")
    
    return results
```

#### PP-PET Selective Analysis
```python
def analyze_pp_pet_selective_designs(analyzer, sequences: list):
    """Analyze PP-PET selective peptide designs."""
    print("\n=== PP-PET SELECTIVE DESIGN ANALYSIS ===")
    
    # Set design type
    analyzer.set_design_types(['pp_pet_selective'])
    
    # Run analysis
    results = analyzer.run_design_specific_analysis(sequences, 'pp_pet_selective')
    
    # Display key findings
    print("\nKey Findings:")
    
    # Selectivity insights
    if 'pp_pet_selectivity' in results:
        sel_results = results['pp_pet_selectivity']
        
        # Top selective positions
        top_positions = [p + 1 for p in sel_results['top_selective_positions']]
        print(f"  Most selective positions: {top_positions}")
        
        # Amino acid preferences
        pp_favoring = sel_results['pp_favoring_aas']
        pet_favoring = sel_results['pet_favoring_aas']
        
        if pp_favoring:
            top_pp = max(pp_favoring.items(), key=lambda x: x[1])
            print(f"  Strongest PP-favoring amino acid: {top_pp[0]} (score: {top_pp[1]:.4f})")
        
        if pet_favoring:
            top_pet = min(pet_favoring.items(), key=lambda x: x[1])
            print(f"  Strongest PET-favoring amino acid: {top_pet[0]} (score: {top_pet[1]:.4f})")
        
        # Overall metrics
        metrics = sel_results['overall_selectivity_metrics']
        print(f"  Mean selectivity: {metrics['mean_selectivity']:.4f}")
        print(f"  Max selectivity: {metrics['max_selectivity']:.4f}")
    
    return results
```

#### Single Plastic Analysis
```python
def analyze_single_plastic_designs(analyzer, sequences: list, plastic_type: str = None):
    """Analyze single plastic binding peptide designs."""
    print(f"\n=== SINGLE PLASTIC DESIGN ANALYSIS ===")
    
    # Set design type
    analyzer.set_design_types(['single_plastic'])
    
    # Run analysis
    results = analyzer.run_design_specific_analysis(sequences, 'single_plastic')
    
    # Display key findings
    print("\nKey Findings:")
    
    # Position importance
    if 'position_importance' in results:
        pos_results = results['position_importance']
        for plastic, data in pos_results.items():
            top_pos = max(range(len(data['mean_importance'])), 
                         key=lambda i: data['mean_importance'][i])
            print(f"  {plastic}: Most important position is {top_pos + 1}")
    
    return results
```

### 6. Main Analysis Workflow
```python
def run_complete_analysis():
    """Run complete SHAP analysis for all design types."""
    print("=== COMPLETE SHAP ANALYSIS WORKFLOW ===")
    
    # Initialize analyzer
    analyzer = initialize_analyzer()
    
    # Analyze each design type
    all_results = {}
    
    # 1. Promiscuous analysis
    if os.path.exists(SEQUENCE_FILES['promiscuous']):
        print("\n" + "="*50)
        sequences = load_sequences_from_csv(SEQUENCE_FILES['promiscuous'])
        sequences = validate_sequences(sequences)
        if sequences:
            all_results['promiscuous'] = analyze_promiscuous_designs(analyzer, sequences)
    
    # 2. PP-PET selective analysis
    if os.path.exists(SEQUENCE_FILES['pp_pet_selective']):
        print("\n" + "="*50)
        sequences = load_sequences_from_csv(SEQUENCE_FILES['pp_pet_selective'])
        sequences = validate_sequences(sequences)
        if sequences:
            all_results['pp_pet_selective'] = analyze_pp_pet_selective_designs(analyzer, sequences)
    
    # 3. Single plastic analysis
    if os.path.exists(SEQUENCE_FILES['single_plastic']):
        print("\n" + "="*50)
        sequences = load_sequences_from_csv(SEQUENCE_FILES['single_plastic'])
        sequences = validate_sequences(sequences)
        if sequences:
            all_results['single_plastic'] = analyze_single_plastic_designs(analyzer, sequences)
    
    print("\n" + "="*50)
    print("✓ ANALYSIS COMPLETE!")
    print(f"Results saved to: {RESULTS_DIR}")
    print("Check the visualizations and reports folders for detailed outputs.")
    
    return all_results
```

### 7. Results Summary and Visualization
```python
def display_results_summary(results: dict):
    """Display a summary of all analysis results."""
    print("\n=== ANALYSIS RESULTS SUMMARY ===")
    
    for design_type, result in results.items():
        print(f"\n{design_type.upper()} Design:")
        print(f"  Design type: {result.get('design_type', 'Unknown')}")
        print(f"  Analysis completed: ✓")
        
        # Show key metrics based on design type
        if design_type == 'promiscuous':
            if 'promiscuous_specific' in result:
                prom = result['promiscuous_specific']
                conserved = len(prom.get('conserved_positions', []))
                variable = len(prom.get('variable_positions', []))
                print(f"  Conserved positions: {conserved}")
                print(f"  Variable positions: {variable}")
        
        elif design_type == 'pp_pet_selective':
            if 'pp_pet_selectivity' in result:
                sel = result['pp_pet_selectivity']
                metrics = sel.get('overall_selectivity_metrics', {})
                print(f"  Mean selectivity: {metrics.get('mean_selectivity', 'N/A'):.4f}")
                print(f"  Max selectivity: {metrics.get('max_selectivity', 'N/A'):.4f}")

def plot_comparison_summary(results: dict):
    """Create comparison plots across design types."""
    # This function would create comparison visualizations
    # Implementation depends on what you want to compare
    pass
```

### 8. Execution Cell
```python
# Execute the complete analysis
if __name__ == "__main__":
    # Run complete analysis
    results = run_complete_analysis()
    
    # Display summary
    display_results_summary(results)
    
    # Optional: Create comparison plots
    # plot_comparison_summary(results)
```

## Required CSV File Format

### Promiscuous Sequences CSV
```csv
Sequence
MKHHRIWTAWMW
ARNDCQEGHILK
RSTVWYNDCQEG
...
```

### PP-PET Selective Sequences CSV
```csv
Sequence
WWWWWWWWWWWW
RRRRRRRRRRRR
...
```

### Single Plastic Sequences CSV
```csv
Sequence
AAAAAAAAAAAA
GGGGGGGGGGGG
...
```

## Next Steps for Implementation

1. **Create the Jupyter notebook** with the structure above
2. **Update model paths** in the configuration section to match your actual trained model locations
3. **Create sequence CSV files** in the `sequences_to_analyze/` folder
4. **Run the notebook** to execute the analysis
5. **Review results** in the `shap_results/` folder
6. **Customize visualizations** as needed for your research

## Expected Outputs

- **Position importance plots** for each plastic type
- **Amino acid contribution heatmaps** showing which AAs matter at each position
- **PP-PET selectivity analysis** with detailed selectivity patterns
- **Promiscuous pattern analysis** showing conserved vs variable positions
- **Sequence motif discovery** for each design type
- **Comprehensive JSON reports** with all analysis data

The notebook will provide a complete workflow for analyzing your peptide designs and understanding the molecular basis of their binding properties!
