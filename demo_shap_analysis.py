#!/usr/bin/env python3
"""
Demo script to test SHAP analysis on trained LSTM models.

This script demonstrates how to use the SHAP analysis framework with your trained models.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from peptide_shap_analysis import PeptideSHAPAnalyzer
from shap_utils import discover_trained_models, print_model_discovery_report, get_model_paths_for_analysis

def demo_pp_pet_analysis():
    """
    Demo SHAP analysis focusing on PP vs PET selectivity.
    """
    print("=== Demo: PP vs PET Selectivity Analysis ===")
    
    # Discover available models
    print("1. Discovering trained models...")
    discovered_models = discover_trained_models()
    
    # Find sessions with both PP and PET models
    suitable_sessions = []
    for session_name, models in discovered_models.items():
        if 'PP' in models and 'PET' in models:
            suitable_sessions.append(session_name)
    
    if not suitable_sessions:
        print("No sessions found with both PP and PET models.")
        print("Looking for individual models...")
        
        # Get individual models
        pp_sessions = [s for s, m in discovered_models.items() if 'PP' in m]
        pet_sessions = [s for s, m in discovered_models.items() if 'PET' in m]
        
        if pp_sessions and pet_sessions:
            # Use models from different sessions
            pp_session = pp_sessions[0]
            pet_session = pet_sessions[0]
            
            model_paths = {
                'PP': discovered_models[pp_session]['PP'],
                'PET': discovered_models[pet_session]['PET']
            }
            print(f"Using PP model from: {pp_session}")
            print(f"Using PET model from: {pet_session}")
        else:
            print("Error: Could not find both PP and PET models")
            return
    else:
        # Use the first suitable session
        session_name = suitable_sessions[0]
        model_paths = {
            'PP': discovered_models[session_name]['PP'],
            'PET': discovered_models[session_name]['PET']
        }
        print(f"Using models from session: {session_name}")
    
    print(f"Model paths: {model_paths}")
    
    # Initialize SHAP analyzer
    print("\n2. Initializing SHAP analyzer...")
    analyzer = PeptideSHAPAnalyzer(results_dir="shap_results/demo_pp_pet")
    
    # Load models
    print("\n3. Loading trained models...")
    try:
        analyzer.load_trained_models(model_paths)
        if not analyzer.models:
            print("Error: Failed to load any models")
            return
        print(f"✓ Loaded {len(analyzer.models)} models: {list(analyzer.models.keys())}")
    except Exception as e:
        print(f"Error loading models: {e}")
        return
    
    # Prepare background data
    print("\n4. Preparing background data...")
    try:
        analyzer.prepare_background_data(plastic_type="PP", n_background=50)
        if analyzer.background_data is None:
            print("Error: Failed to prepare background data")
            return
        print(f"✓ Background data shape: {analyzer.background_data.shape}")
    except Exception as e:
        print(f"Error preparing background data: {e}")
        return
    
    # Initialize explainers
    print("\n5. Initializing SHAP explainers...")
    try:
        analyzer.initialize_explainers()
        if not analyzer.explainers:
            print("Error: Failed to initialize SHAP explainers")
            return
        print(f"✓ Initialized {len(analyzer.explainers)} explainers")
    except Exception as e:
        print(f"Error initializing explainers: {e}")
        return
    
    # Test sequences for analysis
    test_sequences = [
        'MKHHRIWTAWMW',  # Example sequence
        'ADEFGHIKLMNQ',  # Diverse amino acids
        'RSTVWYNDCQEG',  # Another diverse set
        'WWWWWWWWWWWW',  # Hydrophobic
        'RRRRRRRRRRRR',  # Charged
    ]
    
    print(f"\n6. Analyzing {len(test_sequences)} test sequences...")
    
    try:
        # Run complete analysis
        results = analyzer.run_complete_analysis(test_sequences, save_results=True)
        
        print("\n=== Analysis Complete! ===")
        print(f"Results saved to: {analyzer.results_dir}")
        print("\nKey findings:")
        
        # Show position importance
        if 'position_importance' in results:
            pos_results = results['position_importance']
            for plastic, data in pos_results.items():
                top_pos = max(range(len(data['mean_importance'])), 
                             key=lambda i: data['mean_importance'][i])
                print(f"  {plastic}: Most important position is {top_pos + 1}")
        
        # Show selectivity insights
        if 'cross_plastic_comparison' in results:
            cross_results = results['cross_plastic_comparison']
            if 'selectivity_patterns' in cross_results and 'PP_PET' in cross_results['selectivity_patterns']:
                pp_pet_data = cross_results['selectivity_patterns']['PP_PET']
                print(f"  PP vs PET selectivity analysis completed")
                
                pp_favoring = pp_pet_data.get('pp_favoring_aas', {})
                pet_favoring = pp_pet_data.get('pet_favoring_aas', {})
                
                if pp_favoring:
                    top_pp = max(pp_favoring.items(), key=lambda x: x[1])
                    print(f"    Strongest PP-favoring amino acid: {top_pp[0]}")
                
                if pet_favoring:
                    top_pet = min(pet_favoring.items(), key=lambda x: x[1])
                    print(f"    Strongest PET-favoring amino acid: {top_pet[0]}")
        
        print(f"\nCheck {analyzer.results_dir}/visualizations/ for plots")
        print(f"Check {analyzer.results_dir}/reports/ for detailed results")
        
        return True
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main demo function."""
    print("SHAP Analysis Demo for Peptide-Plastic Binding Models")
    print("=" * 55)
    
    # Check if we have the required data
    if not os.path.exists("onehot_train_val_test"):
        print("Error: onehot_train_val_test directory not found")
        print("Please ensure you have preprocessed data available")
        return
    
    if not os.path.exists("ScoreModel_Results_onehot"):
        print("Error: ScoreModel_Results_onehot directory not found")
        print("Please ensure you have trained LSTM models available")
        return
    
    # Run the demo
    success = demo_pp_pet_analysis()
    
    if success:
        print("\n🎉 Demo completed successfully!")
        print("\nTo run your own analysis, use:")
        print("  python run_shap_analysis.py --sequences 'YOUR,SEQUENCES,HERE' --pp-pet-analysis")
        print("  python run_shap_analysis.py --test-sequences --all-plastics")
    else:
        print("\n❌ Demo failed. Please check the error messages above.")

if __name__ == "__main__":
    main()
