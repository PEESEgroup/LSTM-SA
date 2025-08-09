# SHAP Analysis for Peptide-Plastic Binding Models

This directory contains a comprehensive SHAP (SHapley Additive exPlanations) analysis framework for interpreting your trained LSTM models that predict peptide-plastic binding affinity.

## Overview

SHAP analysis helps answer key questions about your peptide design models:
- **Which amino acid positions are most important for binding?**
- **Which specific amino acids drive binding affinity?**
- **How do binding patterns differ between plastic types?**
- **What makes a peptide selective for PP over PET?**
- **What sequence motifs are important for binding?**

## Files Structure

```
├── peptide_shap_analysis.py     # Main SHAP analysis class
├── shap_analysis_methods.py     # Analysis methods (position, AA, cross-plastic, motifs)
├── shap_utils.py               # Utility functions for model discovery
├── run_shap_analysis.py        # Command-line script for easy usage
├── demo_shap_analysis.py       # Demo script showing PP vs PET analysis
├── example_shap_usage.py       # Simple usage examples
└── shap_results/               # Output directory for all results
    ├── explanations/           # Raw SHAP values (pickled)
    ├── visualizations/         # Plots and heatmaps
    └── reports/               # JSON files with detailed results
```

## Quick Start

### 1. Install Dependencies
```bash
pip install shap seaborn
```

### 2. Discover Your Trained Models
```bash
python shap_utils.py
```
This will show all available trained LSTM models and their paths.

### 3. Run Basic Analysis
```bash
# Analyze specific sequences across PP and PET models
python run_shap_analysis.py --sequences "MKHHRIWTAWMW,ADEFGHIKLMNQ" --pp-pet-analysis

# Analyze test sequences across all available models
python run_shap_analysis.py --test-sequences --all-plastics --complete-analysis

# Analyze optimized sequences from simulated annealing
python run_shap_analysis.py --sa-results-dir "simulated_annealing/Results/your_session"
```

### 4. Run Demo
```bash
python demo_shap_analysis.py
```

## Analysis Types

### 1. Position-Level Analysis
- Identifies which of the 12 amino acid positions are most critical for binding
- Compares position importance across different plastic types
- **Output**: Bar plots showing position importance, correlation heatmaps

### 2. Amino Acid-Level Analysis  
- Shows which specific amino acids at each position contribute to binding
- Reveals amino acid preferences for different plastic types
- **Output**: 12×18 heatmaps showing amino acid contributions, global importance plots

### 3. Cross-Plastic Comparison
- **PP vs PET Selectivity**: Identifies features that make peptides selective
- **Multi-binding vs Single-binding**: Compares patterns for promiscuous vs specific binders
- **Conserved vs Variable Positions**: Shows which positions are consistent across plastics
- **Output**: Selectivity heatmaps, difference plots, conservation analysis

### 4. Sequence Motif Discovery
- Finds important 3-mer motifs in high-binding sequences
- Identifies common motifs across plastic types
- Scores motifs by their SHAP importance
- **Output**: Motif frequency plots, importance rankings, common motif heatmaps

## Advanced Usage

### Using the Python API

```python
from peptide_shap_analysis import PeptideSHAPAnalyzer

# Initialize analyzer
analyzer = PeptideSHAPAnalyzer(results_dir="my_analysis")

# Load your trained models
model_paths = {
    'PP': 'path/to/PP/model/Trained_Models',
    'PET': 'path/to/PET/model/Trained_Models'
}
analyzer.load_trained_models(model_paths)

# Prepare for analysis
analyzer.prepare_background_data(plastic_type="PP", n_background=100)
analyzer.initialize_explainers()

# Analyze your sequences
my_sequences = ['MKHHRIWTAWMW', 'ADEFGHIKLMNQ']
results = analyzer.run_complete_analysis(my_sequences)
```

### Individual Analysis Components

```python
# Generate SHAP values only
shap_results = analyzer.generate_shap_values(sequences)

# Run specific analyses
position_results = analyzer.analyze_position_importance(shap_results)
aa_results = analyzer.analyze_amino_acid_contributions(shap_results)
cross_results = analyzer.analyze_cross_plastic_comparison(shap_results)
motif_results = analyzer.discover_sequence_motifs(shap_results)
```

## Command Line Options

### Input Sources
- `--sequences "SEQ1,SEQ2,SEQ3"`: Comma-separated sequences
- `--sequences-file file.csv`: CSV or text file with sequences
- `--test-sequences`: Use test sequences from your dataset
- `--sa-results-dir path/`: Use optimized sequences from simulated annealing

### Model Selection
- `--plastic-types PP,PET,PE`: Analyze specific plastic types
- `--pp-pet-analysis`: Focus on PP vs PET selectivity
- `--all-plastics`: Analyze all available plastic types

### Analysis Options
- `--complete-analysis`: Run all analysis types
- `--n-sequences 100`: Number of test sequences to analyze
- `--output-dir custom_results/`: Custom output directory

## Interpreting Results

### Position Importance Plots
- **Bar heights**: Relative importance of each position (1-12)
- **Higher bars**: More critical positions for binding
- **Compare across plastics**: Different binding mechanisms

### Amino Acid Heatmaps
- **Rows**: 18 amino acids (A, D, E, F, G, H, I, K, L, M, N, Q, R, S, T, V, W, Y)
- **Columns**: 12 peptide positions
- **Colors**: Red = positive contribution, Blue = negative contribution
- **Intensity**: Strength of contribution

### PP vs PET Selectivity
- **Difference heatmap**: Shows amino acids favoring PP (red) vs PET (blue)
- **Position selectivity**: Which positions drive selectivity
- **Favoring amino acids**: Lists of PP-preferring and PET-preferring residues

### Motif Analysis
- **Frequency**: How often motifs appear in top sequences
- **Importance**: SHAP-based scoring of motif significance
- **Common motifs**: Motifs shared across plastic types

## Output Files

### Visualizations (PNG files)
- `{plastic}_position_importance.png`: Position-level importance
- `{plastic}_aa_heatmap.png`: Amino acid contribution heatmaps
- `{plastic}_global_aa_importance.png`: Global amino acid importance
- `pp_pet_selectivity_analysis.png`: PP vs PET selectivity patterns
- `multi_vs_single_binding_patterns.png`: Multi-binding analysis
- `{plastic}_motif_analysis.png`: Motif importance and frequency
- `common_motifs_heatmap.png`: Cross-plastic motif comparison

### Reports (JSON files)
- `position_importance_results.json`: Detailed position statistics
- `amino_acid_contributions_results.json`: Complete amino acid analysis
- `cross_plastic_comparison_results.json`: Cross-plastic insights
- `sequence_motifs_results.json`: Motif discovery results
- `complete_analysis_summary.json`: Comprehensive analysis summary

### Raw Data (PKL files)
- `complete_analysis_shap_values.pkl`: Raw SHAP values for all sequences

## Tips for Analysis

### 1. Model Selection
- Use models with similar architectures for fair comparison
- Check model performance (R²) before analysis
- For PP vs PET analysis, ensure both models are well-trained

### 2. Sequence Selection
- Include diverse sequences for comprehensive insights
- Use high-binding sequences for motif discovery
- Compare optimized vs random sequences

### 3. Background Data
- Use 50-100 background samples for stable results
- Background should represent the training distribution
- More background samples = more accurate but slower analysis

### 4. Interpretation
- Focus on patterns rather than individual values
- Compare results across multiple plastic types
- Validate insights with known biochemical properties

## Troubleshooting

### Common Issues

**1. "No trained models found"**
- Run `python shap_utils.py` to see available models
- Ensure model directories contain `model_info.json` and `model.pth`
- Check that model_type is 'lstm' in model_info.json

**2. "Failed to load models"**
- Verify model paths are correct
- Check that all required files exist in the model directory
- Ensure models were trained with compatible PyTorch version

**3. "Error preparing background data"**
- Ensure `onehot_train_val_test/` directory exists
- Check that the specified plastic type has training data
- Verify data files are not corrupted

**4. "SHAP explainer initialization failed"**
- Reduce background sample size (`--n-background 50`)
- Check model compatibility with SHAP
- Ensure sufficient GPU/CPU memory

### Memory Management
- Use smaller batch sizes for large analyses
- Reduce number of background samples if needed
- Process sequences in smaller chunks for very large datasets

## Research Applications

### 1. Peptide Design Optimization
- Use position importance to guide amino acid substitutions
- Focus optimization on high-importance positions
- Use selectivity insights for targeted design

### 2. Understanding Binding Mechanisms
- Compare patterns across plastic types to understand binding differences
- Identify conserved binding features across plastics
- Discover plastic-specific binding requirements

### 3. Validation of Simulated Annealing
- Compare SHAP-identified important positions with SA optimization patterns
- Validate that SA is making biochemically sensible changes
- Use SHAP insights to improve SA move probabilities

### 4. Model Comparison
- Compare SHAP patterns across different model architectures
- Validate that models learn consistent patterns
- Identify model-specific biases or artifacts

## Citation

If you use this SHAP analysis framework in your research, please cite:

```bibtex
@article{peptide_design_2025,
  title={AI-Driven Rational Design of Promiscuous and Selective Plastic-Binding Peptides with SHAP Analysis},
  author={[Your Names]},
  journal={[Journal]},
  year={2025}
}
```

## Support

For questions or issues:
1. Check this README for troubleshooting tips
2. Examine the example scripts for usage patterns
3. Review the demo script for a complete workflow example
