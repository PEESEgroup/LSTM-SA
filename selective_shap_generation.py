import pandas as pd
from generate_shap import PeptideSHAPGenerator

if __name__ == "__main__":
    #Load the model paths
    pp_pet_model_paths = {
        'PP': 'ScoreModel_Results_onehot/exp_onehot_lstm_PP_l_2_h_512/model_type-lstm_epochs-500_learning_rate-0.001_batch_size-32_n_samples-346789_early_stopping_patience-10/Trained_Models/',
        'PET': 'ScoreModel_Results_onehot/exp_onehot_lstm_PET_l_2_h_512/model_type-lstm_epochs-500_learning_rate-0.001_batch_size-32_n_samples-353581_early_stopping_patience-10/Trained_Models/'
    }

    #Load the sequences to perform SHAP analysis on
    pp_selective_seq = pd.read_csv('Results/top1000_PP_selective_designs.csv')

    pp_selective_seq = list(pp_selective_seq.iloc[:, 0])

    pp_selective_shap_generator = PeptideSHAPGenerator(plastic_type="pp_pet_selective", device="cuda:1", explainer_type="gradient")
    pp_selective_shap_generator.initialize_explainers(pp_pet_model_paths, n_samples=200)
    result = pp_selective_shap_generator.generate_shap_analysis(pp_selective_seq)