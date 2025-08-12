import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import json
from collections import defaultdict, Counter
from scipy.stats import pearsonr
from sklearn.cluster import KMeans
import warnings

# Additional methods for the PeptideSHAPAnalyzer class
class SHAPAnalysisMethods:
    """
    Analysis methods for SHAP values in peptide-plastic binding models.
    Focuses on promiscuous (multi-binding) and selective (PP-PET) designs.
    """
    
    def __init__(self, analyzer):
        """Initialize with reference to main analyzer."""
        self.analyzer = analyzer
        self.amino_acids = analyzer.amino_acids
        self.results_dir = analyzer.results_dir
    
    def analyze_position_importance(self, shap_results: Dict, save_plots: bool = True) -> Dict:
        """
        Analyze position-level importance across peptide sequences.
        
        Parameters:
        - shap_results: Dictionary containing SHAP values for each plastic type
        - save_plots: Whether to save visualization plots
        
        Returns:
        - Dictionary containing position importance analysis results
        """
        print("Analyzing position-level importance...")
        
        position_importance = {}
        
        for plastic_type, results in shap_results.items():
            shap_values = results['shap_values']
            sequences = results['sequences']
            
            # Sum absolute SHAP values across amino acid dimensions for each position
            # shap_values shape: (n_sequences, seq_len, n_amino_acids)
            position_scores = np.abs(shap_values).sum(axis=2)  # Sum across amino acids
            
            # Calculate statistics for each position
            position_stats = {
                'mean_importance': np.mean(position_scores, axis=0),
                'std_importance': np.std(position_scores, axis=0),
                'median_importance': np.median(position_scores, axis=0),
                'max_importance': np.max(position_scores, axis=0),
                'min_importance': np.min(position_scores, axis=0)
            }
            
            position_importance[plastic_type] = position_stats
            
            # Create visualization
            if save_plots:
                self._plot_position_importance(plastic_type, position_stats)
        
        # Cross-plastic comparison
        if len(position_importance) > 1:
            self._analyze_position_correlations(position_importance, save_plots)
        
        # Save results
        self._save_analysis_results(position_importance, "position_importance")
        
        return position_importance
    
    def _plot_position_importance(self, plastic_type: str, position_stats: Dict) -> None:
        """Plot position importance for a single plastic type."""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        positions = range(1, 13)  # 12 positions
        
        # Plot 1: Mean importance with error bars
        ax1.bar(positions, position_stats['mean_importance'], 
                yerr=position_stats['std_importance'], 
                alpha=0.7, capsize=5, color='steelblue')
        ax1.set_xlabel('Peptide Position')
        ax1.set_ylabel('Mean SHAP Importance')
        ax1.set_title(f'{plastic_type} - Position-Level Importance')
        ax1.grid(True, alpha=0.3)
        ax1.set_xticks(positions)
        
        # Plot 2: Box plot showing distribution
        # This would require individual sequence data, so we'll use min/max for now
        ax2.fill_between(positions, 
                        position_stats['min_importance'], 
                        position_stats['max_importance'], 
                        alpha=0.3, label='Min-Max Range')
        ax2.plot(positions, position_stats['median_importance'], 'ro-', label='Median')
        ax2.plot(positions, position_stats['mean_importance'], 'bo-', label='Mean')
        ax2.set_xlabel('Peptide Position')
        ax2.set_ylabel('SHAP Importance')
        ax2.set_title(f'{plastic_type} - Position Importance Distribution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_xticks(positions)
        
        plt.tight_layout()
        save_path = self.results_dir / "visualizations" / f"{plastic_type}_position_importance.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved position importance plot for {plastic_type}")
    
    def _analyze_position_correlations(self, position_importance: Dict, save_plots: bool = True) -> None:
        """Analyze correlations between position importance across plastic types."""
        plastic_types = list(position_importance.keys())
        n_plastics = len(plastic_types)
        
        # Create correlation matrix
        correlation_matrix = np.zeros((n_plastics, n_plastics))
        
        for i, plastic1 in enumerate(plastic_types):
            for j, plastic2 in enumerate(plastic_types):
                importance1 = position_importance[plastic1]['mean_importance']
                importance2 = position_importance[plastic2]['mean_importance']
                corr, _ = pearsonr(importance1, importance2)
                correlation_matrix[i, j] = corr
        
        if save_plots:
            # Plot correlation heatmap
            plt.figure(figsize=(8, 6))
            sns.heatmap(correlation_matrix, 
                       annot=True, 
                       xticklabels=plastic_types, 
                       yticklabels=plastic_types,
                       cmap='coolwarm', 
                       center=0,
                       square=True)
            plt.title('Position Importance Correlations Across Plastic Types')
            save_path = self.results_dir / "visualizations" / "position_correlations.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print("Saved position correlation heatmap")
    
    def analyze_amino_acid_contributions(self, shap_results: Dict, save_plots: bool = True) -> Dict:
        """
        Analyze amino acid-level contributions for each position.
        
        Parameters:
        - shap_results: Dictionary containing SHAP values for each plastic type
        - save_plots: Whether to save visualization plots
        
        Returns:
        - Dictionary containing amino acid contribution analysis results
        """
        print("Analyzing amino acid-level contributions...")
        
        aa_contributions = {}
        
        for plastic_type, results in shap_results.items():
            shap_values = results['shap_values']
            sequences = results['sequences']
            
            # Calculate mean SHAP values for each amino acid at each position
            # shap_values shape: (n_sequences, seq_len, n_amino_acids)
            mean_shap = np.mean(shap_values, axis=0)  # Average across sequences
            
            # Store results
            aa_contributions[plastic_type] = {
                'mean_shap_matrix': mean_shap,
                'position_aa_importance': {},
                'aa_global_importance': {}
            }
            
            # Calculate importance for each amino acid at each position
            for pos in range(12):  # 12 positions
                pos_importance = {}
                for aa_idx, aa in enumerate(self.amino_acids):
                    pos_importance[aa] = mean_shap[pos, aa_idx]
                aa_contributions[plastic_type]['position_aa_importance'][pos] = pos_importance
            
            # Calculate global amino acid importance (summed across all positions)
            global_aa_importance = {}
            for aa_idx, aa in enumerate(self.amino_acids):
                global_aa_importance[aa] = np.sum(mean_shap[:, aa_idx])
            aa_contributions[plastic_type]['aa_global_importance'] = global_aa_importance
            
            # Create visualizations
            if save_plots:
                self._plot_amino_acid_heatmap(plastic_type, mean_shap)
                self._plot_global_aa_importance(plastic_type, global_aa_importance)
        
        # Save results
        self._save_analysis_results(aa_contributions, "amino_acid_contributions")
        
        return aa_contributions
    
    def _plot_amino_acid_heatmap(self, plastic_type: str, mean_shap: np.ndarray) -> None:
        """Plot amino acid contribution heatmap for a plastic type."""
        plt.figure(figsize=(14, 8))
        
        # Create heatmap
        sns.heatmap(mean_shap.T,  # Transpose to have AA on y-axis, positions on x-axis
                   xticklabels=range(1, 13),  # Positions 1-12
                   yticklabels=self.amino_acids,
                   cmap='RdBu_r',  # Red for positive, Blue for negative
                   center=0,
                   annot=False,  # Too many values to annotate
                   cbar_kws={'label': 'Mean SHAP Value'})
        
        plt.title(f'{plastic_type} - Amino Acid Contributions by Position')
        plt.xlabel('Peptide Position')
        plt.ylabel('Amino Acid')
        
        save_path = self.results_dir / "visualizations" / f"{plastic_type}_aa_heatmap.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved amino acid heatmap for {plastic_type}")
    
    def _plot_global_aa_importance(self, plastic_type: str, global_importance: Dict) -> None:
        """Plot global amino acid importance."""
        plt.figure(figsize=(12, 6))
        
        # Sort amino acids by importance
        sorted_items = sorted(global_importance.items(), key=lambda x: abs(x[1]), reverse=True)
        aas, importances = zip(*sorted_items)
        
        # Create color map (positive = red, negative = blue)
        colors = ['red' if imp > 0 else 'blue' for imp in importances]
        
        plt.bar(aas, importances, color=colors, alpha=0.7)
        plt.xlabel('Amino Acid')
        plt.ylabel('Global SHAP Importance')
        plt.title(f'{plastic_type} - Global Amino Acid Importance')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        
        save_path = self.results_dir / "visualizations" / f"{plastic_type}_global_aa_importance.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Saved global amino acid importance plot for {plastic_type}")
    
    def analyze_cross_plastic_comparison(self, shap_results: Dict, 
                                       focus_on_selectivity: bool = True,
                                       save_plots: bool = True) -> Dict:
        """
        Analyze differences in SHAP patterns across plastic types.
        Focus on PP-PET selectivity and multi-binding vs single-binding patterns.
        
        Parameters:
        - shap_results: Dictionary containing SHAP values for each plastic type
        - focus_on_selectivity: Whether to focus on selectivity analysis
        - save_plots: Whether to save visualization plots
        
        Returns:
        - Dictionary containing cross-plastic comparison results
        """
        print("Analyzing cross-plastic comparisons...")
        
        plastic_types = list(shap_results.keys())
        comparison_results = {
            'plastic_similarities': {},
            'selectivity_patterns': {},
            'multi_vs_single_binding': {}
        }
        
        # 1. Calculate pairwise similarities between plastic types
        for i, plastic1 in enumerate(plastic_types):
            for j, plastic2 in enumerate(plastic_types[i+1:], i+1):
                similarity = self._calculate_shap_similarity(
                    shap_results[plastic1]['shap_values'],
                    shap_results[plastic2]['shap_values']
                )
                comparison_results['plastic_similarities'][f"{plastic1}_{plastic2}"] = similarity
        
        # 2. Focus on PP-PET selectivity if both are available
        if 'PP' in plastic_types and 'PET' in plastic_types:
            pp_pet_analysis = self._analyze_pp_pet_selectivity(
                shap_results['PP'], shap_results['PET']
            )
            comparison_results['selectivity_patterns']['PP_PET'] = pp_pet_analysis
            
            if save_plots:
                self._plot_pp_pet_selectivity(pp_pet_analysis)
        
        # 3. Analyze multi-binding vs single-binding patterns
        if len(plastic_types) > 1:
            multi_binding_analysis = self._analyze_multi_vs_single_binding(shap_results)
            comparison_results['multi_vs_single_binding'] = multi_binding_analysis
            
            if save_plots:
                self._plot_multi_vs_single_patterns(multi_binding_analysis)
        
        # 4. Create comprehensive comparison heatmap
        if save_plots and len(plastic_types) > 1:
            self._plot_comprehensive_comparison(shap_results)
        
        # Save results
        self._save_analysis_results(comparison_results, "cross_plastic_comparison")
        
        return comparison_results
    
    def _calculate_shap_similarity(self, shap1: np.ndarray, shap2: np.ndarray) -> Dict:
        """Calculate similarity metrics between two sets of SHAP values."""
        # Flatten SHAP values for correlation analysis
        flat_shap1 = shap1.flatten()
        flat_shap2 = shap2.flatten()
        
        # Calculate various similarity metrics
        correlation, p_value = pearsonr(flat_shap1, flat_shap2)
        
        # Calculate position-wise correlation
        pos_correlations = []
        for pos in range(12):
            pos_shap1 = shap1[:, pos, :].flatten()
            pos_shap2 = shap2[:, pos, :].flatten()
            pos_corr, _ = pearsonr(pos_shap1, pos_shap2)
            pos_correlations.append(pos_corr)
        
        return {
            'overall_correlation': correlation,
            'p_value': p_value,
            'position_correlations': pos_correlations,
            'mean_position_correlation': np.mean(pos_correlations)
        }
    
    def _analyze_pp_pet_selectivity(self, pp_results: Dict, pet_results: Dict) -> Dict:
        """Analyze PP vs PET selectivity patterns."""
        pp_shap = pp_results['shap_values']
        pet_shap = pet_results['shap_values']
        sequences = pp_results['sequences']
        
        # Calculate difference in SHAP values (PP - PET)
        shap_difference = pp_shap - pet_shap
        
        # Find positions and amino acids that favor PP or PET
        mean_diff = np.mean(shap_difference, axis=0)
        
        # Identify positions with strongest preferences
        position_preferences = np.sum(np.abs(mean_diff), axis=1)
        top_selective_positions = np.argsort(position_preferences)[-5:]  # Top 5 positions
        
        # Identify amino acids with strongest preferences
        aa_preferences = {}
        for aa_idx, aa in enumerate(self.amino_acids):
            aa_preference = np.sum(mean_diff[:, aa_idx])
            aa_preferences[aa] = aa_preference
        
        return {
            'shap_difference_matrix': mean_diff,
            'position_preferences': position_preferences,
            'top_selective_positions': top_selective_positions,
            'amino_acid_preferences': aa_preferences,
            'pp_favoring_aas': {aa: pref for aa, pref in aa_preferences.items() if pref > 0},
            'pet_favoring_aas': {aa: pref for aa, pref in aa_preferences.items() if pref < 0}
        }
    
    def _plot_pp_pet_selectivity(self, pp_pet_analysis: Dict) -> None:
        """Plot PP vs PET selectivity analysis."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Difference heatmap
        sns.heatmap(pp_pet_analysis['shap_difference_matrix'].T,
                   xticklabels=range(1, 13),
                   yticklabels=self.amino_acids,
                   cmap='RdBu_r',
                   center=0,
                   ax=ax1,
                   cbar_kws={'label': 'SHAP Difference (PP - PET)'})
        ax1.set_title('PP vs PET Selectivity Heatmap')
        ax1.set_xlabel('Position')
        ax1.set_ylabel('Amino Acid')
        
        # 2. Position preferences
        ax2.bar(range(1, 13), pp_pet_analysis['position_preferences'], alpha=0.7)
        ax2.set_xlabel('Position')
        ax2.set_ylabel('Selectivity Strength')
        ax2.set_title('Position-wise Selectivity Strength')
        ax2.grid(True, alpha=0.3)
        
        # 3. Amino acid preferences (PP favoring)
        pp_favoring = pp_pet_analysis['pp_favoring_aas']
        if pp_favoring:
            aas, prefs = zip(*sorted(pp_favoring.items(), key=lambda x: x[1], reverse=True))
            ax3.bar(aas, prefs, color='red', alpha=0.7)
            ax3.set_title('PP-Favoring Amino Acids')
            ax3.set_ylabel('Preference Strength')
            ax3.tick_params(axis='x', rotation=45)
        
        # 4. Amino acid preferences (PET favoring)
        pet_favoring = pp_pet_analysis['pet_favoring_aas']
        if pet_favoring:
            aas, prefs = zip(*sorted(pet_favoring.items(), key=lambda x: x[1]))
            ax4.bar(aas, [abs(p) for p in prefs], color='blue', alpha=0.7)
            ax4.set_title('PET-Favoring Amino Acids')
            ax4.set_ylabel('Preference Strength')
            ax4.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        save_path = self.results_dir / "visualizations" / "pp_pet_selectivity_analysis.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✓ Saved PP-PET selectivity analysis plot")
    
    def _analyze_multi_vs_single_binding(self, shap_results: Dict) -> Dict:
        """
        Analyze patterns that distinguish multi-binding from single-binding peptides.
        """
        plastic_types = list(shap_results.keys())
        
        # Calculate consensus patterns (average across all plastic types)
        all_shap_values = []
        for plastic_type in plastic_types:
            all_shap_values.append(shap_results[plastic_type]['shap_values'])
        
        # Stack all SHAP values
        stacked_shap = np.concatenate(all_shap_values, axis=0)
        
        # Calculate mean pattern across all plastic types (multi-binding signature)
        multi_binding_pattern = np.mean(stacked_shap, axis=0)
        
        # Calculate variance across plastic types for each position/amino acid
        plasticity_variance = np.var([np.mean(shap_vals, axis=0) for shap_vals in all_shap_values], axis=0)
        
        # Identify conserved vs variable positions
        position_conservation = np.sum(plasticity_variance, axis=1)
        conserved_positions = np.argsort(position_conservation)[:6]  # Most conserved
        variable_positions = np.argsort(position_conservation)[-6:]  # Most variable
        
        return {
            'multi_binding_pattern': multi_binding_pattern,
            'plasticity_variance': plasticity_variance,
            'position_conservation_scores': position_conservation,
            'conserved_positions': conserved_positions,
            'variable_positions': variable_positions,
            'plastic_specific_patterns': {
                plastic: np.mean(shap_results[plastic]['shap_values'], axis=0) 
                for plastic in plastic_types
            }
        }
    
    def _plot_multi_vs_single_patterns(self, multi_binding_analysis: Dict) -> None:
        """Plot multi-binding vs single-binding pattern analysis."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Multi-binding consensus pattern
        sns.heatmap(multi_binding_analysis['multi_binding_pattern'].T,
                   xticklabels=range(1, 13),
                   yticklabels=self.amino_acids,
                   cmap='RdBu_r',
                   center=0,
                   ax=ax1,
                   cbar_kws={'label': 'Consensus SHAP Value'})
        ax1.set_title('Multi-Binding Consensus Pattern')
        ax1.set_xlabel('Position')
        ax1.set_ylabel('Amino Acid')
        
        # 2. Position plasticity (variance across plastic types)
        position_conservation = multi_binding_analysis['position_conservation_scores']
        ax2.bar(range(1, 13), position_conservation, alpha=0.7, color='green')
        ax2.set_xlabel('Position')
        ax2.set_ylabel('Plasticity Score (Variance)')
        ax2.set_title('Position Plasticity Across Plastic Types')
        ax2.grid(True, alpha=0.3)
        
        # 3. Conserved vs Variable positions
        conserved_pos = multi_binding_analysis['conserved_positions'] + 1  # Convert to 1-indexed
        variable_pos = multi_binding_analysis['variable_positions'] + 1
        
        positions = list(range(1, 13))
        colors = ['red' if pos-1 in multi_binding_analysis['variable_positions'] 
                 else 'blue' if pos-1 in multi_binding_analysis['conserved_positions']
                 else 'gray' for pos in positions]
        
        ax3.bar(positions, position_conservation, color=colors, alpha=0.7)
        ax3.set_xlabel('Position')
        ax3.set_ylabel('Plasticity Score')
        ax3.set_title('Conserved (Blue) vs Variable (Red) Positions')
        ax3.grid(True, alpha=0.3)
        
        # 4. Plasticity heatmap
        sns.heatmap(multi_binding_analysis['plasticity_variance'].T,
                   xticklabels=range(1, 13),
                   yticklabels=self.amino_acids,
                   cmap='Reds',
                   ax=ax4,
                   cbar_kws={'label': 'Variance Across Plastic Types'})
        ax4.set_title('Amino Acid Plasticity Heatmap')
        ax4.set_xlabel('Position')
        ax4.set_ylabel('Amino Acid')
        
        plt.tight_layout()
        save_path = self.results_dir / "visualizations" / "multi_vs_single_binding_patterns.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✓ Saved multi vs single binding patterns plot")
    
    def _plot_comprehensive_comparison(self, shap_results: Dict) -> None:
        """Create a comprehensive comparison plot across all plastic types."""
        plastic_types = list(shap_results.keys())
        n_plastics = len(plastic_types)
        
        fig, axes = plt.subplots(1, n_plastics, figsize=(5*n_plastics, 8))
        if n_plastics == 1:
            axes = [axes]
        
        for idx, plastic_type in enumerate(plastic_types):
            mean_shap = np.mean(shap_results[plastic_type]['shap_values'], axis=0)
            
            sns.heatmap(mean_shap.T,
                       xticklabels=range(1, 13),
                       yticklabels=self.amino_acids if idx == 0 else [],
                       cmap='RdBu_r',
                       center=0,
                       ax=axes[idx],
                       cbar=idx == n_plastics-1,  # Only show colorbar on last plot
                       cbar_kws={'label': 'Mean SHAP Value'} if idx == n_plastics-1 else None)
            
            axes[idx].set_title(f'{plastic_type}')
            axes[idx].set_xlabel('Position')
            if idx == 0:
                axes[idx].set_ylabel('Amino Acid')
        
        plt.suptitle('SHAP Patterns Across All Plastic Types', fontsize=16)
        plt.tight_layout()
        save_path = self.results_dir / "visualizations" / "comprehensive_plastic_comparison.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✓ Saved comprehensive plastic comparison plot")
    
    def discover_sequence_motifs(self, shap_results: Dict, 
                               top_k_sequences: int = 50,
                               motif_length: int = 3,
                               save_plots: bool = True) -> Dict:
        """
        Discover important sequence motifs using SHAP values.
        
        Parameters:
        - shap_results: Dictionary containing SHAP values for each plastic type
        - top_k_sequences: Number of top sequences to analyze for motifs
        - motif_length: Length of motifs to discover
        - save_plots: Whether to save visualization plots
        
        Returns:
        - Dictionary containing discovered motifs and their importance
        """
        print("Discovering sequence motifs...")
        
        motif_results = {}
        
        for plastic_type, results in shap_results.items():
            shap_values = results['shap_values']
            sequences = results['sequences']
            predictions = results['predictions']
            
            # Sort sequences by prediction quality (assuming lower is better for binding)
            sorted_indices = np.argsort(predictions)[:top_k_sequences]
            top_sequences = [sequences[i] for i in sorted_indices]
            top_shap_values = shap_values[sorted_indices]
            
            # Discover motifs
            motifs = self._extract_motifs(top_sequences, top_shap_values, motif_length)
            
            motif_results[plastic_type] = {
                'top_sequences': top_sequences,
                'motifs': motifs,
                'motif_importance_scores': self._score_motifs(motifs, top_shap_values, top_sequences)
            }
            
            if save_plots:
                self._plot_motif_analysis(plastic_type, motif_results[plastic_type])
        
        # Find common motifs across plastic types
        if len(motif_results) > 1:
            common_motifs = self._find_common_motifs(motif_results)
            motif_results['common_motifs'] = common_motifs
            
            if save_plots:
                self._plot_common_motifs(common_motifs)
        
        # Save results
        self._save_analysis_results(motif_results, "sequence_motifs")
        
        return motif_results
    
    def _extract_motifs(self, sequences: List[str], shap_values: np.ndarray, motif_length: int) -> Dict:
        """Extract motifs of specified length from sequences."""
        motif_counts = Counter()
        motif_positions = defaultdict(list)
        
        for seq_idx, sequence in enumerate(sequences):
            for start_pos in range(len(sequence) - motif_length + 1):
                motif = sequence[start_pos:start_pos + motif_length]
                motif_counts[motif] += 1
                motif_positions[motif].append((seq_idx, start_pos))
        
        # Filter motifs that appear at least 2 times
        significant_motifs = {motif: count for motif, count in motif_counts.items() if count >= 2}
        
        return {
            'motif_counts': significant_motifs,
            'motif_positions': dict(motif_positions)
        }
    
    def _score_motifs(self, motifs: Dict, shap_values: np.ndarray, sequences: List[str]) -> Dict:
        """Score motifs based on their SHAP importance."""
        motif_scores = {}
        
        for motif in motifs['motif_counts']:
            positions = motifs['motif_positions'][motif]
            motif_shap_scores = []
            
            for seq_idx, start_pos in positions:
                # Sum SHAP values for the motif region
                motif_region_shap = shap_values[seq_idx, start_pos:start_pos+len(motif), :]
                # Sum absolute values to get total importance
                motif_importance = np.sum(np.abs(motif_region_shap))
                motif_shap_scores.append(motif_importance)
            
            motif_scores[motif] = {
                'mean_importance': np.mean(motif_shap_scores),
                'std_importance': np.std(motif_shap_scores),
                'frequency': motifs['motif_counts'][motif]
            }
        
        return motif_scores
    
    def _plot_motif_analysis(self, plastic_type: str, motif_data: Dict) -> None:
        """Plot motif analysis for a plastic type."""
        motif_scores = motif_data['motif_importance_scores']
        
        if not motif_scores:
            print(f"No significant motifs found for {plastic_type}")
            return
        
        # Sort motifs by importance
        sorted_motifs = sorted(motif_scores.items(), 
                             key=lambda x: x[1]['mean_importance'], 
                             reverse=True)
        
        # Take top 20 motifs for visualization
        top_motifs = sorted_motifs[:20]
        
        if not top_motifs:
            return
        
        motifs, scores_data = zip(*top_motifs)
        importances = [data['mean_importance'] for data in scores_data]
        frequencies = [data['frequency'] for data in scores_data]
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        # Plot 1: Motif importance
        bars1 = ax1.bar(range(len(motifs)), importances, alpha=0.7, color='steelblue')
        ax1.set_xlabel('Motifs')
        ax1.set_ylabel('Mean SHAP Importance')
        ax1.set_title(f'{plastic_type} - Top Motifs by SHAP Importance')
        ax1.set_xticks(range(len(motifs)))
        ax1.set_xticklabels(motifs, rotation=45, ha='right')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Motif frequency
        bars2 = ax2.bar(range(len(motifs)), frequencies, alpha=0.7, color='orange')
        ax2.set_xlabel('Motifs')
        ax2.set_ylabel('Frequency')
        ax2.set_title(f'{plastic_type} - Motif Frequency in Top Sequences')
        ax2.set_xticks(range(len(motifs)))
        ax2.set_xticklabels(motifs, rotation=45, ha='right')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = self.results_dir / "visualizations" / f"{plastic_type}_motif_analysis.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Saved motif analysis plot for {plastic_type}")
    
    def _find_common_motifs(self, motif_results: Dict) -> Dict:
        """Find motifs that appear across multiple plastic types."""
        plastic_types = [pt for pt in motif_results.keys() if pt != 'common_motifs']
        
        # Collect all motifs
        all_motifs = set()
        for plastic_type in plastic_types:
            if 'motifs' in motif_results[plastic_type]:
                all_motifs.update(motif_results[plastic_type]['motifs']['motif_counts'].keys())
        
        # Find motifs that appear in multiple plastic types
        common_motifs = {}
        for motif in all_motifs:
            appearances = {}
            for plastic_type in plastic_types:
                motifs_data = motif_results[plastic_type]['motifs']['motif_counts']
                if motif in motifs_data:
                    appearances[plastic_type] = motifs_data[motif]
            
            if len(appearances) > 1:  # Appears in more than one plastic type
                common_motifs[motif] = appearances
        
        return common_motifs
    
    def _plot_common_motifs(self, common_motifs: Dict) -> None:
        """Plot common motifs across plastic types."""
        if not common_motifs:
            print("No common motifs found across plastic types")
            return
        
        # Sort by total frequency across all plastic types
        sorted_motifs = sorted(common_motifs.items(), 
                             key=lambda x: sum(x[1].values()), 
                             reverse=True)
        
        top_common_motifs = sorted_motifs[:15]  # Top 15 common motifs
        
        if not top_common_motifs:
            return
        
        motifs = [motif for motif, _ in top_common_motifs]
        plastic_types = list(set().union(*[appearances.keys() for _, appearances in top_common_motifs]))
        
        # Create a matrix for heatmap
        frequency_matrix = np.zeros((len(motifs), len(plastic_types)))
        
        for motif_idx, (motif, appearances) in enumerate(top_common_motifs):
            for plastic_idx, plastic_type in enumerate(plastic_types):
                if plastic_type in appearances:
                    frequency_matrix[motif_idx, plastic_idx] = appearances[plastic_type]
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(frequency_matrix,
                   xticklabels=plastic_types,
                   yticklabels=motifs,
                   annot=True,
                   fmt='g',
                   cmap='Blues',
                   cbar_kws={'label': 'Frequency'})
        
        plt.title('Common Motifs Across Plastic Types')
        plt.xlabel('Plastic Type')
        plt.ylabel('Motif')
        plt.tight_layout()
        
        save_path = self.results_dir / "visualizations" / "common_motifs_heatmap.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✓ Saved common motifs heatmap")
    
    def _save_analysis_results(self, results: Dict, analysis_type: str) -> None:
        """Save analysis results to JSON file."""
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
        
        converted_results = convert_numpy(results)
        
        save_path = self.results_dir / "reports" / f"{analysis_type}_results.json"
        with open(save_path, 'w') as f:
            json.dump(converted_results, f, indent=2)
        
        print(f"✓ Saved {analysis_type} results to {save_path}")
    
    def analyze_promiscuous_patterns(self, shap_results: Dict) -> Dict:
        """
        Analyze patterns specific to promiscuous (multi-binding) peptides.
        
        Parameters:
        - shap_results: Dictionary containing SHAP values for all plastic types
        
        Returns:
        - Dictionary containing promiscuous-specific analysis results
        """
        print("Analyzing promiscuous peptide patterns...")
        
        plastic_types = list(shap_results.keys())
        if len(plastic_types) < 2:
            print("Warning: Need at least 2 plastic types for promiscuous analysis")
            return {}
        
        # Calculate consensus patterns across all plastic types
        all_shap_values = []
        for plastic_type in plastic_types:
            all_shap_values.append(shap_results[plastic_type]['shap_values'])
        
        # Stack all SHAP values
        stacked_shap = np.concatenate(all_shap_values, axis=0)
        
        # Calculate mean pattern across all plastic types (multi-binding signature)
        multi_binding_pattern = np.mean(stacked_shap, axis=0)
        
        # Calculate variance across plastic types for each position/amino acid
        plasticity_variance = np.var([np.mean(shap_vals, axis=0) for shap_vals in all_shap_values], axis=0)
        
        # Identify conserved vs variable positions
        position_conservation = np.sum(plasticity_variance, axis=1)
        conserved_positions = np.argsort(position_conservation)[:6]  # Most conserved
        variable_positions = np.argsort(position_conservation)[-6:]  # Most variable
        
        # Calculate position-wise multi-binding strength
        position_multi_binding_strength = np.mean([np.sum(np.abs(shap_vals), axis=2) for shap_vals in all_shap_values], axis=0)
        
        results = {
            'multi_binding_pattern': multi_binding_pattern,
            'plasticity_variance': plasticity_variance,
            'position_conservation_scores': position_conservation,
            'conserved_positions': conserved_positions.tolist(),
            'variable_positions': variable_positions.tolist(),
            'position_multi_binding_strength': position_multi_binding_strength,
            'plastic_specific_patterns': {
                plastic: np.mean(shap_results[plastic]['shap_values'], axis=0) 
                for plastic in plastic_types
            }
        }
        
        # Create visualizations
        self._plot_promiscuous_patterns(results, plastic_types)
        
        return results
    
    def analyze_pp_pet_selectivity(self, shap_results: Dict) -> Dict:
        """
        Analyze PP vs PET selectivity patterns.
        
        Parameters:
        - shap_results: Dictionary containing SHAP values for PP and PET
        
        Returns:
        - Dictionary containing PP-PET selectivity analysis results
        """
        print("Analyzing PP vs PET selectivity patterns...")
        
        if 'PP' not in shap_results or 'PET' not in shap_results:
            print("Error: Need both PP and PET SHAP results for selectivity analysis")
            return {}
        
        pp_shap = shap_results['PP']['shap_values']
        pet_shap = shap_results['PET']['shap_values']
        sequences = shap_results['PP']['sequences']
        
        # Calculate difference in SHAP values (PP - PET)
        # Positive values favor PP, negative values favor PET
        shap_difference = pp_shap - pet_shap
        
        # Calculate mean difference across sequences
        mean_diff = np.mean(shap_difference, axis=0)
        
        # Identify positions with strongest selectivity
        position_selectivity = np.sum(np.abs(mean_diff), axis=1)
        top_selective_positions = np.argsort(position_selectivity)[-5:]  # Top 5 positions
        
        # Identify amino acids with strongest selectivity preferences
        aa_selectivity = {}
        for aa_idx, aa in enumerate(self.amino_acids):
            aa_selectivity[aa] = np.sum(mean_diff[:, aa_idx])
        
        # Group amino acids by preference
        pp_favoring_aas = {aa: pref for aa, pref in aa_selectivity.items() if pref > 0}
        pet_favoring_aas = {aa: pref for aa, pref in aa_selectivity.items() if pref < 0}
        
        # Calculate selectivity strength for each position
        position_pp_preference = np.sum(mean_diff, axis=1)
        
        # Find sequences with strongest selectivity
        sequence_selectivity_scores = []
        for i, seq in enumerate(sequences):
            seq_diff = shap_difference[i]
            seq_selectivity = np.sum(np.abs(seq_diff))
            sequence_selectivity_scores.append({
                'sequence': seq,
                'selectivity_score': seq_selectivity,
                'pp_preference': np.sum(seq_diff),
                'position_contributions': np.sum(np.abs(seq_diff), axis=1).tolist()
            })
        
        # Sort by selectivity score
        sequence_selectivity_scores.sort(key=lambda x: x['selectivity_score'], reverse=True)
        
        results = {
            'shap_difference_matrix': mean_diff,
            'position_selectivity': position_selectivity,
            'top_selective_positions': top_selective_positions.tolist(),
            'amino_acid_selectivity': aa_selectivity,
            'pp_favoring_aas': pp_favoring_aas,
            'pet_favoring_aas': pet_favoring_aas,
            'position_pp_preference': position_pp_preference,
            'sequence_selectivity_ranking': sequence_selectivity_scores[:10],  # Top 10
            'overall_selectivity_metrics': {
                'mean_selectivity': np.mean(position_selectivity),
                'max_selectivity': np.max(position_selectivity),
                'selectivity_variance': np.var(position_selectivity)
            }
        }
        
        # Create visualizations
        self._plot_pp_pet_selectivity_detailed(results)
        
        return results
    
    def _plot_promiscuous_patterns(self, results: Dict, plastic_types: List[str]) -> None:
        """Plot promiscuous pattern analysis."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Multi-binding consensus pattern
        sns.heatmap(results['multi_binding_pattern'].T,
                   xticklabels=range(1, 13),
                   yticklabels=self.amino_acids,
                   cmap='RdBu_r',
                   center=0,
                   ax=ax1,
                   cbar_kws={'label': 'Consensus SHAP Value'})
        ax1.set_title('Multi-Binding Consensus Pattern')
        ax1.set_xlabel('Position')
        ax1.set_ylabel('Amino Acid')
        
        # 2. Position plasticity (variance across plastic types)
        position_conservation = results['position_conservation_scores']
        ax2.bar(range(1, 13), position_conservation, alpha=0.7, color='green')
        ax2.set_xlabel('Position')
        ax2.set_ylabel('Plasticity Score (Variance)')
        ax2.set_title('Position Plasticity Across Plastic Types')
        ax2.grid(True, alpha=0.3)
        
        # 3. Conserved vs Variable positions
        conserved_pos = [p + 1 for p in results['conserved_positions']]
        variable_pos = [p + 1 for p in results['variable_positions']]
        
        positions = list(range(1, 13))
        colors = ['red' if pos in variable_pos else 'blue' if pos in conserved_pos else 'gray' for pos in positions]
        
        ax3.bar(positions, position_conservation, color=colors, alpha=0.7)
        ax3.set_xlabel('Position')
        ax3.set_ylabel('Plasticity Score')
        ax3.set_title('Conserved (Blue) vs Variable (Red) Positions')
        ax3.grid(True, alpha=0.3)
        
        # 4. Multi-binding strength by position
        multi_binding_strength = results['position_multi_binding_strength']
        ax4.bar(range(1, 13), multi_binding_strength, alpha=0.7, color='purple')
        ax4.set_xlabel('Position')
        ax4.set_ylabel('Multi-Binding Strength')
        ax4.set_title('Position-wise Multi-Binding Strength')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = self.results_dir / "visualizations" / "promiscuous_patterns_analysis.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved promiscuous patterns analysis plot")
    
    def _plot_pp_pet_selectivity_detailed(self, results: Dict) -> None:
        """Plot detailed PP-PET selectivity analysis."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Difference heatmap
        sns.heatmap(results['shap_difference_matrix'].T,
                   xticklabels=range(1, 13),
                   yticklabels=self.amino_acids,
                   cmap='RdBu_r',
                   center=0,
                   ax=ax1,
                   cbar_kws={'label': 'SHAP Difference (PP - PET)'})
        ax1.set_title('PP vs PET Selectivity Heatmap')
        ax1.set_xlabel('Position')
        ax1.set_ylabel('Amino Acid')
        
        # 2. Position selectivity strength
        position_selectivity = results['position_selectivity']
        ax2.bar(range(1, 13), position_selectivity, alpha=0.7, color='orange')
        ax2.set_xlabel('Position')
        ax2.set_ylabel('Selectivity Strength')
        ax2.set_title('Position-wise Selectivity Strength')
        ax2.grid(True, alpha=0.3)
        
        # 3. Position PP preference
        position_pp_pref = results['position_pp_preference']
        colors = ['red' if pref > 0 else 'blue' for pref in position_pp_pref]
        ax3.bar(range(1, 13), position_pp_pref, color=colors, alpha=0.7)
        ax3.set_xlabel('Position')
        ax3.set_ylabel('PP Preference (Positive = PP, Negative = PET)')
        ax3.set_title('Position-wise PP vs PET Preference')
        ax3.grid(True, alpha=0.3)
        ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        
        # 4. Top selective sequences
        top_sequences = results['sequence_selectivity_ranking'][:8]
        if top_sequences:
            seq_names = [f"Seq{i+1}" for i in range(len(top_sequences))]
            selectivity_scores = [seq['selectivity_score'] for seq in top_sequences]
            pp_prefs = [seq['pp_preference'] for seq in top_sequences]
            
            colors = ['red' if pref > 0 else 'blue' for pref in pp_prefs]
            ax4.bar(seq_names, selectivity_scores, color=colors, alpha=0.7)
            ax4.set_xlabel('Sequences')
            ax4.set_ylabel('Selectivity Score')
            ax4.set_title('Top Selective Sequences (Red=PP, Blue=PET)')
            ax4.tick_params(axis='x', rotation=45)
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = self.results_dir / "visualizations" / "pp_pet_selectivity_detailed.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved detailed PP-PET selectivity analysis plot")
