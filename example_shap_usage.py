#!/usr/bin/env python3
"""
Simple example showing how to use the SHAP analysis framework.

This shows the basic workflow for analyzing peptide sequences with your trained models.
"""

from peptide_shap_analysis import PeptideSHAPAnalyzer
import sys
import os

# Example: Analyze specific sequences across PP and PET models
def analyze_my_sequences():
    """Example of analyzing specific peptide sequences."""
    
    # Your peptide sequences to analyze
    my_sequences = [
        'MKHHRIWTAWMW',  # Replace with your sequences
        'ADEFGHIKLMNQ',
        'RSTVWYNDCQEG'
    ]
    
    # Specify paths to your trained models
    # You can find these paths by running: python shap_utils.py
    model_paths = {
        'PP': 'ScoreModel_Results_onehot/exp_onehot_lstm_PP_l_2_h_256/model_type-lstm_epochs-500_learning_rate-0.001_batch_size-32_n_samples-346789_early_stopping_patience-10/Trained_Models',
        'PET': 'ScoreModel_Results_onehot/exp_onehot_lstm_PET_l_2_h_256/model_type-lstm_epochs-500_learning_rate-0.001_batch_size-32_n_samples-353581_early_stopping_patience-10/Trained_Models'
    }
    
    # Initialize analyzer
    analyzer = PeptideSHAPAnalyzer(results_dir="shap_results/my_analysis")
    
    # Load models
    analyzer.load_trained_models(model_paths)
    
    # Prepare background data
    analyzer.prepare_background_data(plastic_type="PP", n_background=50)
    
    # Initialize SHAP explainers
    analyzer.initialize_explainers()
    
    # Run analysis
    results = analyzer.run_complete_analysis(my_sequences)
    
    print("Analysis complete! Check shap_results/my_analysis/ for results")
    return results

# Example: Quick position importance analysis
def quick_position_analysis():
    """Quick example focusing on position importance only."""
    
    sequences = ['MKHHRIWTAWMW', 'ADEFGHIKLMNQ']
    
    # Model paths (update these with your actual paths)
    model_paths = {
        'PP': 'ScoreModel_Results_onehot/exp_onehot_lstm_PP_l_2_h_256/model_type-lstm_epochs-500_learning_rate-0.001_batch_size-32_n_samples-346789_early_stopping_patience-10/Trained_Models'
    }
    
    analyzer = PeptideSHAPAnalyzer(results_dir="shap_results/quick_test")
    analyzer.load_trained_models(model_paths)
    analyzer.prepare_background_data()
    analyzer.initialize_explainers()
    
    # Generate SHAP values
    shap_results = analyzer.generate_shap_values(sequences)
    
    # Analyze position importance only
    position_results = analyzer.analyze_position_importance(shap_results)
    
    print("Position importance analysis complete!")
    return position_results

if __name__ == "__main__":
    print("SHAP Analysis Examples")
    print("=" * 30)
    
    # Run one of the examples
    try:
        # Uncomment the analysis you want to run:
        
        # Full analysis:
        # analyze_my_sequences()
        
        # Quick position analysis:
        # quick_position_analysis()
        
        print("Please uncomment one of the example functions to run it.")
        print("Make sure to update the model_paths with your actual trained model paths.")
        print("You can find available model paths by running: python shap_utils.py")
        
    except Exception as e:
        print(f"Error: {e}")
        print("\nMake sure you have:")
        print("1. Trained LSTM models in ScoreModel_Results_onehot/")
        print("2. Preprocessed data in onehot_train_val_test/")
        print("3. Correct model paths in the example functions")
