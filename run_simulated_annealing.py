import argparse
import os
import pandas as pd
import random
from PepBD_surrogate import ScoreModel
from simulated_annealing import PeptideGenerator
import numpy as np

def setup_models(plastic_type, embedding_type):
    if embedding_type == 'one_hot':
        embedding = None
        
        # Common parameters for all score models
        base_params = {
            'model_type': 'lstm',
            'epochs': 500,
            'learning_rate': 0.001,
            'batch_size': 32,
            'device': 'cuda:0'
        }

        # Sample sizes for each plastic type
        n_samples_dict = {
            'PET': 353581,
            'PE': 572406,
            'PP': 346789,
            #'PS': 324661,
            'PVC': 166886,
            'Nylon': 114091
        }

        if plastic_type in ['All', 'PET_only']:
            score_models = []
            for plastic, sample_size in n_samples_dict.items():
                model = ScoreModel(
                    session_name=f'exp_onehot_{plastic}_l_2_h_512',
                    n_samples=sample_size,
                    **base_params
                )
                model_dir = f'ScoreModel_Results_onehot/exp_onehot_lstm_{plastic}_l_2_h_512/model_type-lstm_epochs-500_learning_rate-0.001_batch_size-32_n_samples-{sample_size}_early_stopping_patience-10/Trained_Models'
                model.load_model(model_dir=model_dir)
                score_models.append((plastic, model))
            score_model = score_models
        if plastic_type == 'PP-PET':
            score_models = []
            for plastic, sample_size in n_samples_dict.items():
                if plastic == 'PP' or plastic == 'PET':
                    model = ScoreModel(
                        session_name=f'exp_onehot_{plastic}_l_2_h_512',
                    n_samples=sample_size,
                    **base_params
                    )
                    model_dir = f'ScoreModel_Results_onehot/exp_onehot_lstm_{plastic}_l_2_h_512/model_type-lstm_epochs-500_learning_rate-0.001_batch_size-32_n_samples-{sample_size}_early_stopping_patience-10/Trained_Models'
                    model.load_model(model_dir=model_dir)
                    score_models.append((plastic, model))
                else:
                    continue
            score_model = score_models
        elif plastic_type in n_samples_dict:
            sample_size = n_samples_dict[plastic_type]
            model = ScoreModel(
                session_name=f'exp_onehot_{plastic_type}_l_2_h_512',
                n_samples=sample_size, 
                **base_params
            )
            model_dir = f'ScoreModel_Results_onehot/exp_onehot_lstm_{plastic_type}_l_2_h_512/model_type-lstm_epochs-500_learning_rate-0.001_batch_size-32_n_samples-{sample_size}_early_stopping_patience-10/Trained_Models'
            model.load_model(model_dir=model_dir)
            score_model = [(plastic_type, model)]  # Wrap as a one-element list
        else:
            raise ValueError(f'Unknown plastic type: {plastic_type}')
    else:
        raise ValueError(f'Unknown embedding type: {embedding_type}')
    
    return embedding, score_model

def get_random_sequences(csv_file: str, n_samples: int, seed: int = 42) -> tuple[list, list]:
    """
    Get random sequences and their scores from a CSV file.
    
    Parameters:
    - csv_file: Path to the CSV file containing sequences and scores
    - n_samples: Number of samples to randomly select
    - seed: Random seed for reproducibility
    
    Returns:
    - Tuple of (selected sequences, selected scores)
    """
    # Set random seed for reproducibility
    random.seed(seed)
    
    # Read the CSV file
    df_sequences = pd.read_csv(csv_file)
    
    # Randomly select indices
    selected_indices = random.sample(range(len(df_sequences)), n_samples)
    
    # Get sequences and corresponding scores using same indices
    initial_sequences = df_sequences.iloc[selected_indices, 0].tolist()
    initial_true_scores = df_sequences.iloc[selected_indices, 1].tolist()
    
    print(f"\nSelected {len(initial_sequences)} sequences with their scores:")
    for seq, score in zip(initial_sequences, initial_true_scores):
        print(f"Sequence: {seq}, Score: {score}")
    print()
    
    return initial_sequences, initial_true_scores

def main():
    parser = argparse.ArgumentParser(description='Run simulated annealing for peptide design')
    parser.add_argument('--csv-file', required=True, help='Path to CSV file containing sequences and scores')
    parser.add_argument('--n-samples', type=int, default=5, help='Number of sequences to randomly select')
    parser.add_argument('--session-name', default='terminal_run', help='Name for this session')
    parser.add_argument('--score-threshold', type=float, default=-50.0, help='Threshold for saving intermediate peptides')
    parser.add_argument('--initial-temp', type=float, default=0.5, help='Initial temperature')
    parser.add_argument('--cooling-rate', type=float, default=0.9, help='Cooling rate')
    parser.add_argument('--max-iterations', type=int, default=3000, help='Maximum iterations')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--re-initiate', action='store_true', help='Whether to run optimization twice using best peptide from first run')
    parser.add_argument('--embedding-type', type=str, default='qr', help='Embedding type')
    parser.add_argument('--plastic-type', type=str, default='PET', help='Plastic type')
    
    args = parser.parse_args()
    
    # Get random sequences and scores from CSV
    initial_sequences, initial_true_scores = get_random_sequences(
        args.csv_file, 
        args.n_samples,
        args.seed
    )

    # Setup models
    embedding, score_model = setup_models(args.plastic_type, args.embedding_type)

    # Initialize generator
    generator = PeptideGenerator(
        session_name=args.session_name,
        initial_temperature=args.initial_temp,
        cooling_rate=args.cooling_rate,
        max_iterations=args.max_iterations,
        score_threshold=args.score_threshold,
        seed=args.seed,
        re_initiate=args.re_initiate,
        plastic_type=args.plastic_type
    )
    
    # Run generation
    result_dir = generator.generate_peptides(
        initial_sequences=initial_sequences,
        initial_true_scores=initial_true_scores,
        embedding=embedding,
        embedding_type=args.embedding_type,
        score_model=score_model
    )
    
    print(f"Results saved in: {result_dir}")

if __name__ == "__main__":
    main() 