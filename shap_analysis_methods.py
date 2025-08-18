import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Union
from pathlib import Path
import json
from scipy import stats
from scipy.stats import ttest_rel

# Scientific color palettes
SCIENTIFIC_COLORS = {
    'plastics': {
        'PP': '#e41a1c', 'PE': '#377eb8', 'PET': '#4daf4a', 
        'PVC': '#984ea3', 'Nylon': '#ff7f00',
        'Promiscuous': '#2c2c2c', 'PP-PET': '#8c564b'
    },
    'qualitative': ['#1b9e77', '#d95f02', '#7570b3', '#e7298a', '#66a61e']
}

class SHAPAnalysisMethods:
    """Analysis methods for SHAP values with manuscript-ready visualizations."""
    
    def __init__(self, analyzer):
        self.analyzer = analyzer
        self.amino_acids = analyzer.amino_acids
        self.save_dir = analyzer.save_dir
        self._setup_plot_style()
        
    def normalize_shap_values(self, shap_values: np.ndarray, method: str = 'total_importance') -> np.ndarray:
        """
        Normalize SHAP values for fair comparison across models.
        
        Args:
            shap_values: Array of shape (n_sequences, 12, 18)
            method: 'total_importance' (L1 norm) or 'max_importance' (max norm)
            
        Returns:
            Normalized SHAP values of same shape
        """
        if method == 'total_importance':
            # Each sequence sums to 1.0 across all positions/amino acids
            total_importance = np.sum(np.abs(shap_values), axis=(1,2), keepdims=True)
            return shap_values / (total_importance + 1e-8)
        
        elif method == 'max_importance':
            # Scale by maximum absolute importance per sequence
            max_importance = np.max(np.abs(shap_values), axis=(1,2), keepdims=True)
            return shap_values / (max_importance + 1e-8)
        
        else:
            raise ValueError(f"Unknown normalization method: {method}")
    
    def _setup_directories(self, analysis_type: str = None):
        """Setup organized directory structure for SHAP results."""
        base_dir = self.save_dir.parent.parent  # Go up from explanations/{plastic_type}
        
        # Get analysis type from save_dir if not provided
        if analysis_type is None:
            analysis_type = self.save_dir.name  # e.g., 'promiscuous', 'pp_pet_selective'
        
        self.raw_data_dir = base_dir / "raw_data" / analysis_type
        self.reports_dir = base_dir / "reports" / analysis_type
        self.visualizations_dir = base_dir / "visualizations" / analysis_type
        
        # Create directories
        self.raw_data_dir.mkdir(exist_ok=True, parents=True)
        self.reports_dir.mkdir(exist_ok=True, parents=True)
        self.visualizations_dir.mkdir(exist_ok=True, parents=True)
        
        return {
            'raw_data': self.raw_data_dir,
            'reports': self.reports_dir, 
            'visualizations': self.visualizations_dir
        }
        
    def _setup_plot_style(self):
        """Configure matplotlib for manuscript-ready figures."""
        plt.rcParams.update({
            'font.family': 'DejaVu Sans', 'font.size': 16, 'axes.labelsize': 18,
            'axes.titlesize': 20, 'figure.dpi': 300, 'savefig.dpi': 300,
            'savefig.format': 'png', 'savefig.bbox': 'tight',
            'axes.grid': False, 'grid.alpha': 0.3,
            'axes.spines.top': False, 'axes.spines.right': False
        })
    
    def analyze_position_importance(self, shap_results: Dict, save_plots: bool = True) -> Dict:
        """Analyze position-level importance with statistical analysis."""
        print("Analyzing position-level importance...")
        
        if shap_results['analysis_type'] == 'promiscuous':
            analysis = self._analyze_promiscuous_positions(shap_results)
        elif shap_results['analysis_type'] == 'pp_pet_selective':
            analysis = self._analyze_pp_pet_positions(shap_results)
        else:
            analysis = self._analyze_single_plastic_positions(shap_results)
        
        if save_plots:
            self._plot_position_analysis(analysis, shap_results['analysis_type'])
        
        self._save_results(analysis, "position_importance_analysis")
        return analysis
    
    def _analyze_promiscuous_positions(self, shap_results: Dict) -> Dict:
        """Analyze position importance for promiscuous designs."""
        sequences = shap_results['sequences']
        avg_shap = shap_results['average_shap_values']  # (n_sequences, 12, 18)
        individual_shap = shap_results['individual_shap_values']
        
        # Normalize SHAP values for fair comparison
        avg_shap_normalized = self.normalize_shap_values(avg_shap, method='total_importance')
        
        # Calculate position importance (sum of absolute SHAP values across amino acids)
        avg_position_importance = np.sum(np.abs(avg_shap_normalized), axis=2)  # (n_sequences, 12)
        
        # Calculate for individual plastics with normalization
        individual_position_importance = {}
        for plastic, data in individual_shap.items():
            plastic_shap = data['shap_values']
            plastic_shap_normalized = self.normalize_shap_values(plastic_shap, method='total_importance')
            individual_position_importance[plastic] = np.sum(np.abs(plastic_shap_normalized), axis=2)
        
        # Average of individuals for comparison
        individual_stack = np.stack(list(individual_position_importance.values()), axis=0)
        avg_individual_importance = np.mean(individual_stack, axis=0)
        
        # Statistical analysis: paired t-test for each position
        position_stats = {}
        for pos in range(12):
            prom_pos = avg_position_importance[:, pos]
            indiv_pos = avg_individual_importance[:, pos]
            
            t_stat, p_val = ttest_rel(prom_pos, indiv_pos)
            cohens_d = (np.mean(prom_pos) - np.mean(indiv_pos)) / np.sqrt((np.var(prom_pos) + np.var(indiv_pos)) / 2)
            
            position_stats[f'position_{pos+1}'] = {
                'promiscuous_mean': np.mean(prom_pos),
                'promiscuous_std': np.std(prom_pos),
                'individual_mean': np.mean(indiv_pos),
                'individual_std': np.std(indiv_pos),
                'difference': np.mean(prom_pos - indiv_pos),
                't_statistic': t_stat,
                'p_value': p_val,
                'cohens_d': cohens_d,
                'significant': p_val < 0.05
            }
        
        return {
            'analysis_type': 'promiscuous',
            'sequences': sequences,
            'promiscuous_position_importance': avg_position_importance,
            'individual_position_importance': individual_position_importance,
            'position_statistics': position_stats,
            'summary': {
                'significant_positions': [k for k, v in position_stats.items() if v['significant']],
                'mean_effect_size': np.mean([v['cohens_d'] for v in position_stats.values()])
            }
        }
    
    def _analyze_pp_pet_positions(self, shap_results: Dict) -> Dict:
        """Analyze position importance for PP-PET selective designs."""
        sequences = shap_results['sequences']
        diff_shap = shap_results['difference_shap_values']
        pp_shap = shap_results['pp_shap_values']['shap_values']
        pet_shap = shap_results['pet_shap_values']['shap_values']
        
        # Normalize SHAP values for fair comparison
        diff_shap_normalized = self.normalize_shap_values(diff_shap, method='total_importance')
        pp_shap_normalized = self.normalize_shap_values(pp_shap, method='total_importance')
        pet_shap_normalized = self.normalize_shap_values(pet_shap, method='total_importance')
        
        # Calculate position importance
        diff_position_importance = np.sum(np.abs(diff_shap_normalized), axis=2)
        pp_position_importance = np.sum(np.abs(pp_shap_normalized), axis=2)
        pet_position_importance = np.sum(np.abs(pet_shap_normalized), axis=2)
        
        # Statistical analysis
        position_stats = {}
        for pos in range(12):
            diff_pos = diff_position_importance[:, pos]
            pp_pos = pp_position_importance[:, pos]
            pet_pos = pet_position_importance[:, pos]
            
            t_stat_pp, p_val_pp = ttest_rel(diff_pos, pp_pos)
            t_stat_pet, p_val_pet = ttest_rel(diff_pos, pet_pos)
            
            position_stats[f'position_{pos+1}'] = {
                'selectivity_mean': np.mean(diff_pos),
                'selectivity_std': np.std(diff_pos),
                'pp_mean': np.mean(pp_pos),
                'pet_mean': np.mean(pet_pos),
                'p_val_vs_pp': p_val_pp,
                'p_val_vs_pet': p_val_pet,
                'significant_vs_pp': p_val_pp < 0.05,
                'significant_vs_pet': p_val_pet < 0.05
            }
        
        return {
            'analysis_type': 'pp_pet_selective',
            'sequences': sequences,
            'selectivity_position_importance': diff_position_importance,
            'pp_position_importance': pp_position_importance,
            'pet_position_importance': pet_position_importance,
            'position_statistics': position_stats
        }
    
    def _analyze_single_plastic_positions(self, shap_results: Dict) -> Dict:
        """Analyze position importance for single plastic designs."""
        sequences = shap_results['sequences']
        shap_values = shap_results['shap_values']
        plastic_type = shap_results['plastic_type']
        
        # Normalize SHAP values for fair comparison
        shap_values_normalized = self.normalize_shap_values(shap_values, method='total_importance')
        
        position_importance = np.sum(np.abs(shap_values_normalized), axis=2)
        
        position_stats = {}
        for pos in range(12):
            pos_values = position_importance[:, pos]
            position_stats[f'position_{pos+1}'] = {
                'mean': np.mean(pos_values),
                'std': np.std(pos_values),
                'median': np.median(pos_values)
            }
        
        return {
            'analysis_type': 'single_plastic',
            'plastic_type': plastic_type,
            'sequences': sequences,
            'position_importance': position_importance,
            'position_statistics': position_stats
        }
    
    def _plot_position_analysis(self, analysis: Dict, analysis_type: str):
        """Create position importance plots."""
        if analysis_type == 'promiscuous':
            self._plot_promiscuous_positions(analysis)
        elif analysis_type == 'pp_pet_selective':
            self._plot_pp_pet_positions(analysis)
        else:
            self._plot_single_plastic_positions(analysis)
    
    def _plot_promiscuous_positions(self, analysis: Dict):
        """Plot promiscuous position analysis."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
        
        positions = np.arange(1, 13)
        stats = analysis['position_statistics']
        
        # Use even position labels for cleaner x-axis
        position_labels = [2, 4, 6, 8, 10, 12]
        position_ticks = [1, 3, 5, 7, 9, 11]  # 0-indexed positions for these labels
        
        # 1. Mean importance comparison
        prom_means = [stats[f'position_{i}']['promiscuous_mean'] for i in range(1, 13)]
        prom_stds = [stats[f'position_{i}']['promiscuous_std'] for i in range(1, 13)]
        indiv_means = [stats[f'position_{i}']['individual_mean'] for i in range(1, 13)]
        indiv_stds = [stats[f'position_{i}']['individual_std'] for i in range(1, 13)]
        
        x = np.arange(len(positions))
        width = 0.35
        
        ax1.bar(x - width/2, prom_means, width, yerr=prom_stds, 
               label='Promiscuous', color=SCIENTIFIC_COLORS['plastics']['Promiscuous'], 
               alpha=0.8, capsize=3)
        ax1.bar(x + width/2, indiv_means, width, yerr=indiv_stds,
               label='Avg Individual', color=SCIENTIFIC_COLORS['qualitative'][0], 
               alpha=0.8, capsize=3)
        
        ax1.set_xlabel('Position')
        ax1.set_ylabel('Mean SHAP Importance')
        ax1.set_title('Position Importance: Promiscuous vs Individual', fontsize=16)
        ax1.set_xticks(position_ticks)
        ax1.set_xticklabels(position_labels)
        ax1.legend()
        
        # 2. Significance plot
        differences = [stats[f'position_{i}']['difference'] for i in range(1, 13)]
        p_values = [stats[f'position_{i}']['p_value'] for i in range(1, 13)]
        colors = ['red' if p < 0.05 else 'gray' for p in p_values]
        
        ax2.bar(positions, differences, color=colors, alpha=0.7)
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax2.set_xlabel('Position')
        ax2.set_ylabel('Difference (Promiscuous - Individual)')
        ax2.set_title('Differences (red = p < 0.05)', fontsize=16)
        ax2.set_xticks([i for i in position_labels])
        ax2.set_xticklabels(position_labels)
        
        # 3. Individual plastic comparison
        individual_data = analysis['individual_position_importance']
        for plastic in individual_data.keys():
            plastic_means = np.mean(individual_data[plastic], axis=0)
            ax3.plot(positions, plastic_means, 'o-', label=plastic, 
                    color=SCIENTIFIC_COLORS['plastics'][plastic], linewidth=2, markersize=4)
        
        prom_means_array = np.mean(analysis['promiscuous_position_importance'], axis=0)
        ax3.plot(positions, prom_means_array, 's-', label='Promiscuous', 
                color=SCIENTIFIC_COLORS['plastics']['Promiscuous'], linewidth=3, markersize=5)
        
        ax3.set_xlabel('Position')
        ax3.set_ylabel('Mean SHAP Importance')
        ax3.set_title('Position Profiles', fontsize=16)
        ax3.set_xticks([i for i in position_labels])
        ax3.set_xticklabels(position_labels)
        # Smaller legend font and better positioning
        ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
        
        # 4. Effect sizes with legend
        effect_sizes = [stats[f'position_{i}']['cohens_d'] for i in range(1, 13)]
        colors = ['red' if abs(d) > 0.5 else 'orange' if abs(d) > 0.2 else 'gray' for d in effect_sizes]
        
        bars = ax4.bar(positions, effect_sizes, color=colors, alpha=0.7)
        ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax4.set_xlabel('Position')
        ax4.set_ylabel("Cohen's d")
        ax4.set_title('Effect Sizes', fontsize=16)
        ax4.set_xticks([i for i in position_labels])
        ax4.set_xticklabels(position_labels)
        
        # Add legend for effect sizes
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='red', alpha=0.7, label='Large (|d| > 0.5)'),
            Patch(facecolor='orange', alpha=0.7, label='Medium (|d| > 0.2)'),
            Patch(facecolor='gray', alpha=0.7, label='Small (|d| ≤ 0.2)')
        ]
        ax4.legend(handles=legend_elements, loc='upper left', fontsize=9)
        
        plt.tight_layout()
        dirs = self._setup_directories()
        save_path = dirs['visualizations'] / "position_analysis_promiscuous.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved to {save_path}")
    
    def _plot_pp_pet_positions(self, analysis: Dict):
        """Plot PP-PET position analysis."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
        
        positions = np.arange(1, 13)
        stats = analysis['position_statistics']
        
        # 1. Three-way comparison
        sel_means = [stats[f'position_{i}']['selectivity_mean'] for i in range(1, 13)]
        pp_means = [stats[f'position_{i}']['pp_mean'] for i in range(1, 13)]
        pet_means = [stats[f'position_{i}']['pet_mean'] for i in range(1, 13)]
        
        x = np.arange(len(positions))
        width = 0.25
        
        ax1.bar(x - width, sel_means, width, label='PP-PET Selective', 
               color=SCIENTIFIC_COLORS['plastics']['PP-PET'], alpha=0.8)
        ax1.bar(x, pp_means, width, label='PP Individual', 
               color=SCIENTIFIC_COLORS['plastics']['PP'], alpha=0.8)
        ax1.bar(x + width, pet_means, width, label='PET Individual', 
               color=SCIENTIFIC_COLORS['plastics']['PET'], alpha=0.8)
        
        ax1.set_xlabel('Position')
        ax1.set_ylabel('Mean SHAP Importance')
        ax1.set_title('Position Importance: PP-PET Selective vs Individual')
        ax1.set_xticks(x)
        ax1.set_xticklabels(positions)
        ax1.legend()
        
        # 2. Significance heatmap
        p_vals_pp = [stats[f'position_{i}']['p_val_vs_pp'] for i in range(1, 13)]
        p_vals_pet = [stats[f'position_{i}']['p_val_vs_pet'] for i in range(1, 13)]
        
        sig_matrix = np.array([[-np.log10(p) if p > 0 else 0 for p in p_vals_pp],
                              [-np.log10(p) if p > 0 else 0 for p in p_vals_pet]])
        
        im = ax2.imshow(sig_matrix, cmap='Reds', aspect='auto')
        ax2.set_xticks(range(12))
        ax2.set_xticklabels(positions)
        ax2.set_yticks([0, 1])
        ax2.set_yticklabels(['vs PP', 'vs PET'])
        ax2.set_title('Significance (-log10 p-value)')
        cbar = plt.colorbar(im, ax=ax2)
        cbar.set_label('-log10(p-value)', rotation=270, labelpad=20)
        
        # 3. Profile comparison
        sel_profile = np.mean(analysis['selectivity_position_importance'], axis=0)
        pp_profile = np.mean(analysis['pp_position_importance'], axis=0)
        pet_profile = np.mean(analysis['pet_position_importance'], axis=0)
        
        ax3.plot(positions, sel_profile, 's-', label='Selective', 
                color=SCIENTIFIC_COLORS['plastics']['PP-PET'], linewidth=3)
        ax3.plot(positions, pp_profile, 'o-', label='PP', 
                color=SCIENTIFIC_COLORS['plastics']['PP'], linewidth=2)
        ax3.plot(positions, pet_profile, 'o-', label='PET', 
                color=SCIENTIFIC_COLORS['plastics']['PET'], linewidth=2)
        
        ax3.set_xlabel('Position')
        ax3.set_ylabel('Mean SHAP Importance')
        ax3.set_title('Position Profiles')
        ax3.legend()
        
        # 4. Selectivity strength
        ax4.bar(positions, np.abs(sel_profile), 
               color=SCIENTIFIC_COLORS['plastics']['PP-PET'], alpha=0.7)
        ax4.set_xlabel('Position')
        ax4.set_ylabel('Selectivity Strength')
        ax4.set_title('Position Selectivity Strength')
        
        plt.tight_layout()
        dirs = self._setup_directories()
        save_path = dirs['visualizations'] / "position_analysis_pp_pet.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved to {save_path}")
    
    def _plot_single_plastic_positions(self, analysis: Dict):
        """Plot single plastic position analysis."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
        
        positions = np.arange(1, 13)
        stats = analysis['position_statistics']
        plastic_type = analysis['plastic_type']
        
        # 1. Mean importance
        means = [stats[f'position_{i}']['mean'] for i in range(1, 13)]
        stds = [stats[f'position_{i}']['std'] for i in range(1, 13)]
        
        ax1.bar(positions, means, yerr=stds, 
               color=SCIENTIFIC_COLORS['plastics'][plastic_type], alpha=0.8, capsize=3)
        ax1.set_xlabel('Position')
        ax1.set_ylabel('Mean SHAP Importance')
        ax1.set_title(f'Position Importance - {plastic_type}')
        
        # 2. Individual profiles
        position_importance = analysis['position_importance']
        for i in range(len(analysis['sequences'])):
            ax2.plot(positions, position_importance[i, :], 'o-', alpha=0.6, linewidth=1)
        ax2.plot(positions, means, 's-', color='black', linewidth=3, label='Mean')
        ax2.set_xlabel('Position')
        ax2.set_ylabel('SHAP Importance')
        ax2.set_title('Individual Sequence Profiles')
        ax2.legend()
        
        # 3. Position ranking
        position_ranks = np.argsort(means)[::-1] + 1
        colors = plt.cm.viridis(np.linspace(0, 1, 12))
        ax3.bar(positions, 13 - position_ranks, color=colors)
        ax3.set_xlabel('Position')
        ax3.set_ylabel('Importance Rank')
        ax3.set_title('Position Rankings')
        
        # 4. Statistics summary
        ax4.text(0.1, 0.8, f"Analysis: {plastic_type}", fontsize=14, fontweight='bold')
        ax4.text(0.1, 0.6, f"Sequences: {len(analysis['sequences'])}", fontsize=12)
        ax4.text(0.1, 0.4, f"Most important: Position {np.argmax(means) + 1}", fontsize=12)
        ax4.text(0.1, 0.2, f"Least important: Position {np.argmin(means) + 1}", fontsize=12)
        ax4.axis('off')
        
        plt.tight_layout()
        dirs = self._setup_directories()
        save_path = dirs['visualizations'] / f"position_analysis_{plastic_type.lower()}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved to {save_path}")
    
    def analyze_amino_acid_contributions(self, shap_results: Dict, save_plots: bool = True) -> Dict:
        """Analyze amino acid-level contributions with statistical analysis."""
        print("Analyzing amino acid contributions...")
        
        if shap_results['analysis_type'] == 'promiscuous':
            analysis = self._analyze_promiscuous_amino_acids(shap_results)
        elif shap_results['analysis_type'] == 'pp_pet_selective':
            analysis = self._analyze_pp_pet_amino_acids(shap_results)
        else:
            analysis = self._analyze_single_plastic_amino_acids(shap_results)
        
        if save_plots:
            self._plot_amino_acid_analysis(analysis, shap_results['analysis_type'])
        
        self._save_results(analysis, "amino_acid_analysis")
        return analysis
    
    def _analyze_promiscuous_amino_acids(self, shap_results: Dict) -> Dict:
        """Analyze amino acid contributions for promiscuous designs."""
        sequences = shap_results['sequences']
        avg_shap = shap_results['average_shap_values']
        individual_shap = shap_results['individual_shap_values']
        
        # Normalize SHAP values for fair comparison
        avg_shap_normalized = self.normalize_shap_values(avg_shap, method='total_importance')
        
        # Global amino acid importance (sum across positions)
        avg_aa_importance = np.sum(np.abs(avg_shap_normalized), axis=1)  # (n_sequences, 18)
        
        individual_aa_importance = {}
        for plastic, data in individual_shap.items():
            plastic_shap_normalized = self.normalize_shap_values(data['shap_values'], method='total_importance')
            individual_aa_importance[plastic] = np.sum(np.abs(plastic_shap_normalized), axis=1)
        
        # Average of individuals
        individual_stack = np.stack(list(individual_aa_importance.values()), axis=0)
        avg_individual_aa = np.mean(individual_stack, axis=0)
        
        # Statistical analysis
        aa_stats = {}
        for aa_idx, aa in enumerate(self.amino_acids):
            prom_aa = avg_aa_importance[:, aa_idx]
            indiv_aa = avg_individual_aa[:, aa_idx]
            
            t_stat, p_val = ttest_rel(prom_aa, indiv_aa)
            cohens_d = (np.mean(prom_aa) - np.mean(indiv_aa)) / np.sqrt((np.var(prom_aa) + np.var(indiv_aa)) / 2)
            
            aa_stats[aa] = {
                'promiscuous_mean': np.mean(prom_aa),
                'individual_mean': np.mean(indiv_aa),
                'difference': np.mean(prom_aa - indiv_aa),
                'p_value': p_val,
                'cohens_d': cohens_d,
                'significant': p_val < 0.05
            }
        
        return {
            'analysis_type': 'promiscuous',
            'sequences': sequences,
            'promiscuous_aa_importance': avg_aa_importance,
            'individual_aa_importance': individual_aa_importance,
            'amino_acid_statistics': aa_stats,
            'summary': {
                'significant_amino_acids': [aa for aa, stats in aa_stats.items() if stats['significant']],
                'most_differential_aa': max(aa_stats.items(), key=lambda x: abs(x[1]['cohens_d']))[0]
            }
        }
    
    def _analyze_pp_pet_amino_acids(self, shap_results: Dict) -> Dict:
        """Analyze amino acid contributions for PP-PET selective designs."""
        sequences = shap_results['sequences']
        diff_shap = shap_results['difference_shap_values']
        pp_shap = shap_results['pp_shap_values']['shap_values']
        pet_shap = shap_results['pet_shap_values']['shap_values']
        
        # Normalize SHAP values for fair comparison
        diff_shap_normalized = self.normalize_shap_values(diff_shap, method='total_importance')
        pp_shap_normalized = self.normalize_shap_values(pp_shap, method='total_importance')
        pet_shap_normalized = self.normalize_shap_values(pet_shap, method='total_importance')
        
        # Global amino acid importance
        diff_aa_importance = np.sum(np.abs(diff_shap_normalized), axis=1)
        pp_aa_importance = np.sum(np.abs(pp_shap_normalized), axis=1)
        pet_aa_importance = np.sum(np.abs(pet_shap_normalized), axis=1)
        
        # Statistical analysis
        aa_stats = {}
        for aa_idx, aa in enumerate(self.amino_acids):
            diff_aa = diff_aa_importance[:, aa_idx]
            pp_aa = pp_aa_importance[:, aa_idx]
            pet_aa = pet_aa_importance[:, aa_idx]
            
            t_stat_pp, p_val_pp = ttest_rel(diff_aa, pp_aa)
            t_stat_pet, p_val_pet = ttest_rel(diff_aa, pet_aa)
            
            aa_stats[aa] = {
                'selectivity_mean': np.mean(diff_aa),
                'pp_mean': np.mean(pp_aa),
                'pet_mean': np.mean(pet_aa),
                'p_val_vs_pp': p_val_pp,
                'p_val_vs_pet': p_val_pet,
                'significant_vs_pp': p_val_pp < 0.05,
                'significant_vs_pet': p_val_pet < 0.05
            }
        
        return {
            'analysis_type': 'pp_pet_selective',
            'sequences': sequences,
            'selectivity_aa_importance': diff_aa_importance,
            'pp_aa_importance': pp_aa_importance,
            'pet_aa_importance': pet_aa_importance,
            'amino_acid_statistics': aa_stats
        }
    
    def _analyze_single_plastic_amino_acids(self, shap_results: Dict) -> Dict:
        """Analyze amino acid contributions for single plastic designs."""
        sequences = shap_results['sequences']
        shap_values = shap_results['shap_values']
        plastic_type = shap_results['plastic_type']
        
        # Normalize SHAP values for fair comparison
        shap_values_normalized = self.normalize_shap_values(shap_values, method='total_importance')
        
        # Global amino acid importance
        aa_importance = np.sum(np.abs(shap_values_normalized), axis=1)
        
        # Statistics
        aa_stats = {}
        for aa_idx, aa in enumerate(self.amino_acids):
            aa_values = aa_importance[:, aa_idx]
            aa_stats[aa] = {
                'mean': np.mean(aa_values),
                'std': np.std(aa_values),
                'median': np.median(aa_values)
            }
        
        # Ranking
        aa_ranking = sorted(aa_stats.items(), key=lambda x: x[1]['mean'], reverse=True)
        
        return {
            'analysis_type': 'single_plastic',
            'plastic_type': plastic_type,
            'sequences': sequences,
            'aa_importance': aa_importance,
            'amino_acid_statistics': aa_stats,
            'amino_acid_ranking': aa_ranking,
            'summary': {
                'most_important_aa': aa_ranking[0][0],
                'top_5_aa': [aa for aa, _ in aa_ranking[:5]]
            }
        }
    
    def _plot_amino_acid_analysis(self, analysis: Dict, analysis_type: str):
        """Create amino acid contribution plots."""
        if analysis_type == 'promiscuous':
            self._plot_promiscuous_amino_acids(analysis)
        elif analysis_type == 'pp_pet_selective':
            self._plot_pp_pet_amino_acids(analysis)
        else:
            self._plot_single_plastic_amino_acids(analysis)
    
    def _plot_promiscuous_amino_acids(self, analysis: Dict):
        """Plot promiscuous amino acid analysis."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        aa_stats = analysis['amino_acid_statistics']
        amino_acids = list(aa_stats.keys())
        
        # 1. Global comparison
        prom_means = [aa_stats[aa]['promiscuous_mean'] for aa in amino_acids]
        indiv_means = [aa_stats[aa]['individual_mean'] for aa in amino_acids]
        
        x = np.arange(len(amino_acids))
        width = 0.35
        
        ax1.bar(x - width/2, prom_means, width, label='Promiscuous', 
               color=SCIENTIFIC_COLORS['plastics']['Promiscuous'], alpha=0.8)
        ax1.bar(x + width/2, indiv_means, width, label='Avg Individual', 
               color=SCIENTIFIC_COLORS['qualitative'][0], alpha=0.8)
        
        ax1.set_xlabel('Amino Acid')
        ax1.set_ylabel('Mean SHAP Importance')
        ax1.set_title('Global Amino Acid Importance')
        ax1.set_xticks(x)
        ax1.set_xticklabels(amino_acids, rotation=45)
        ax1.legend()
        
        # 2. Significance and effect sizes
        p_values = [aa_stats[aa]['p_value'] for aa in amino_acids]
        effect_sizes = [aa_stats[aa]['cohens_d'] for aa in amino_acids]
        colors = ['red' if p < 0.05 else 'gray' for p in p_values]
        
        ax2.scatter(range(len(amino_acids)), effect_sizes, c=colors, s=100, alpha=0.7)
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax2.set_xlabel('Amino Acid')
        ax2.set_ylabel("Cohen's d")
        ax2.set_title('Effect Sizes (red = significant)')
        ax2.set_xticks(range(len(amino_acids)))
        ax2.set_xticklabels(amino_acids, rotation=45)
        
        # 3. Individual plastic heatmap
        individual_data = analysis['individual_aa_importance']
        plastic_types = list(individual_data.keys())
        heatmap_data = np.array([np.mean(individual_data[plastic], axis=0) for plastic in plastic_types])
        
        im = ax3.imshow(heatmap_data, cmap='viridis', aspect='auto')
        ax3.set_xticks(range(len(amino_acids)))
        ax3.set_xticklabels(amino_acids, rotation=45)
        ax3.set_yticks(range(len(plastic_types)))
        ax3.set_yticklabels(plastic_types)
        ax3.set_title('Individual Plastic Importance')
        cbar = plt.colorbar(im, ax=ax3)
        cbar.set_label('SHAP Importance', rotation=270, labelpad=20)
        
        # 4. Difference profile
        differences = [aa_stats[aa]['difference'] for aa in amino_acids]
        colors = ['red' if aa_stats[aa]['significant'] else 'gray' for aa in amino_acids]
        
        ax4.bar(amino_acids, differences, color=colors, alpha=0.8)
        ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax4.set_xlabel('Amino Acid')
        ax4.set_ylabel('Difference (Promiscuous - Individual)')
        ax4.set_title('Amino Acid Differences')
        ax4.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        dirs = self._setup_directories()
        save_path = dirs['visualizations'] / "amino_acid_analysis_promiscuous.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved to {save_path}")
    
    def _plot_pp_pet_amino_acids(self, analysis: Dict):
        """Plot PP-PET amino acid analysis."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        aa_stats = analysis['amino_acid_statistics']
        amino_acids = list(aa_stats.keys())
        
        # 1. Three-way comparison
        sel_means = [aa_stats[aa]['selectivity_mean'] for aa in amino_acids]
        pp_means = [aa_stats[aa]['pp_mean'] for aa in amino_acids]
        pet_means = [aa_stats[aa]['pet_mean'] for aa in amino_acids]
        
        x = np.arange(len(amino_acids))
        width = 0.25
        
        ax1.bar(x - width, sel_means, width, label='Selective', 
               color=SCIENTIFIC_COLORS['plastics']['PP-PET'], alpha=0.8)
        ax1.bar(x, pp_means, width, label='PP', 
               color=SCIENTIFIC_COLORS['plastics']['PP'], alpha=0.8)
        ax1.bar(x + width, pet_means, width, label='PET', 
               color=SCIENTIFIC_COLORS['plastics']['PET'], alpha=0.8)
        
        ax1.set_xlabel('Amino Acid')
        ax1.set_ylabel('Mean SHAP Importance')
        ax1.set_title('Amino Acid Importance Comparison')
        ax1.set_xticks(x)
        ax1.set_xticklabels(amino_acids, rotation=45)
        ax1.legend()
        
        # 2. Significance heatmap
        p_vals_pp = [aa_stats[aa]['p_val_vs_pp'] for aa in amino_acids]
        p_vals_pet = [aa_stats[aa]['p_val_vs_pet'] for aa in amino_acids]
        
        sig_matrix = np.array([[-np.log10(p) if p > 0 else 0 for p in p_vals_pp],
                              [-np.log10(p) if p > 0 else 0 for p in p_vals_pet]])
        
        im = ax2.imshow(sig_matrix, cmap='Reds', aspect='auto')
        ax2.set_xticks(range(len(amino_acids)))
        ax2.set_xticklabels(amino_acids, rotation=45)
        ax2.set_yticks([0, 1])
        ax2.set_yticklabels(['vs PP', 'vs PET'])
        ax2.set_title('Significance (-log10 p)')
        cbar = plt.colorbar(im, ax=ax2)
        cbar.set_label('-log10(p-value)', rotation=270, labelpad=20)
        
        # 3. Selectivity strength
        selectivity_strength = [abs(sel_means[i]) for i in range(len(amino_acids))]
        ax3.bar(amino_acids, selectivity_strength, 
               color=SCIENTIFIC_COLORS['plastics']['PP-PET'], alpha=0.8)
        ax3.set_xlabel('Amino Acid')
        ax3.set_ylabel('Selectivity Strength')
        ax3.set_title('Amino Acid Selectivity')
        ax3.tick_params(axis='x', rotation=45)
        
        # 4. Profile comparison
        ax4.plot(range(len(amino_acids)), pp_means, 'o-', label='PP', 
                color=SCIENTIFIC_COLORS['plastics']['PP'], linewidth=2)
        ax4.plot(range(len(amino_acids)), pet_means, 's-', label='PET', 
                color=SCIENTIFIC_COLORS['plastics']['PET'], linewidth=2)
        ax4.plot(range(len(amino_acids)), sel_means, '^-', label='Selective', 
                color=SCIENTIFIC_COLORS['plastics']['PP-PET'], linewidth=3)
        
        ax4.set_xlabel('Amino Acid')
        ax4.set_ylabel('Mean SHAP Importance')
        ax4.set_title('Amino Acid Profiles')
        ax4.set_xticks(range(len(amino_acids)))
        ax4.set_xticklabels(amino_acids, rotation=45)
        ax4.legend()
        
        plt.tight_layout()
        dirs = self._setup_directories()
        save_path = dirs['visualizations'] / "amino_acid_analysis_pp_pet.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved to {save_path}")
    
    def _plot_single_plastic_amino_acids(self, analysis: Dict):
        """Plot single plastic amino acid analysis."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        aa_stats = analysis['amino_acid_statistics']
        plastic_type = analysis['plastic_type']
        aa_ranking = analysis['amino_acid_ranking']
        
        # 1. Ranking
        top_aa = [aa for aa, _ in aa_ranking]
        top_means = [aa_stats[aa]['mean'] for aa in top_aa]
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(top_aa)))
        ax1.bar(top_aa, top_means, color=colors, alpha=0.8)
        ax1.set_xlabel('Amino Acid')
        ax1.set_ylabel('Mean SHAP Importance')
        ax1.set_title(f'Amino Acid Ranking - {plastic_type}')
        ax1.tick_params(axis='x', rotation=45)
        
        # 2. Heatmap across sequences
        aa_importance = analysis['aa_importance']
        im = ax2.imshow(aa_importance.T, cmap='viridis', aspect='auto')
        ax2.set_xticks(range(len(analysis['sequences'])))
        ax2.set_xticklabels([f'Seq{i+1}' for i in range(len(analysis['sequences']))], rotation=45)
        ax2.set_yticks(range(len(self.amino_acids)))
        ax2.set_yticklabels(self.amino_acids)
        ax2.set_title('Importance Across Sequences')
        cbar = plt.colorbar(im, ax=ax2)
        cbar.set_label('SHAP Importance', rotation=270, labelpad=20)
        
        # 3. Top vs bottom
        top_5 = analysis['summary']['top_5_aa']
        bottom_5 = [aa for aa, _ in aa_ranking[-5:]]
        
        top_values = [aa_stats[aa]['mean'] for aa in top_5]
        bottom_values = [aa_stats[aa]['mean'] for aa in bottom_5]
        
        x_pos = np.arange(5)
        width = 0.35
        
        ax3.bar(x_pos - width/2, top_values, width, label='Top 5', alpha=0.8)
        ax3.bar(x_pos + width/2, bottom_values, width, label='Bottom 5', alpha=0.8)
        ax3.set_xlabel('Rank')
        ax3.set_ylabel('Mean SHAP Importance')
        ax3.set_title('Top vs Bottom Amino Acids')
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(['1st', '2nd', '3rd', '4th', '5th'])
        ax3.legend()
        
        # 4. Summary
        ax4.text(0.1, 0.8, f"Analysis: {plastic_type}", fontsize=14, fontweight='bold')
        ax4.text(0.1, 0.6, f"Most important: {analysis['summary']['most_important_aa']}", fontsize=12)
        ax4.text(0.1, 0.4, f"Top 5: {', '.join(top_5)}", fontsize=12, wrap=True)
        ax4.axis('off')
        
        plt.tight_layout()
        dirs = self._setup_directories()
        save_path = dirs['visualizations'] / f"amino_acid_analysis_{plastic_type.lower()}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved to {save_path}")
    
    def _save_results(self, results: Dict, filename: str):
        """Save analysis results to organized directories."""
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.bool_):
                return bool(obj)
            elif isinstance(obj, bool):
                return obj
            elif isinstance(obj, dict):
                return {key: convert_numpy(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            else:
                return obj
        
        # Setup directories
        dirs = self._setup_directories()
        
        # Separate sequences and raw data from analysis summaries
        sequences = results.get('sequences', [])
        analysis_summary = {k: v for k, v in results.items() if k != 'sequences'}
        
        # Save sequences separately 
        if sequences:
            sequences_data = {
                'sequences': sequences,
                'n_sequences': len(sequences),
                'analysis_type': results.get('analysis_type', 'unknown')
            }
            sequences_path = dirs['raw_data'] / f"{filename}_sequences.json"
            with open(sequences_path, 'w') as f:
                json.dump(sequences_data, f, indent=2)
            print(f"Saved sequences to {sequences_path}")
        
        # Save analysis summary (without large arrays)
        summary_data = {}
        for key, value in analysis_summary.items():
            # Skip large numpy arrays in summary, keep only statistics
            if key.endswith('_statistics') or key == 'summary' or key == 'analysis_type':
                summary_data[key] = convert_numpy(value)
            elif key.endswith('_importance') and isinstance(value, dict):
                # For nested dictionaries, only keep statistics
                summary_data[key] = {k: v for k, v in value.items() 
                                   if not isinstance(v, np.ndarray)}
        
        summary_path = dirs['reports'] / f"{filename}_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary_data, f, indent=2)
        print(f"Saved analysis summary to {summary_path}")
        
        # Save raw arrays separately if needed (for advanced analysis)
        raw_data = {}
        for key, value in analysis_summary.items():
            if isinstance(value, np.ndarray):
                raw_data[key] = value
            elif isinstance(value, dict):
                for subkey, subvalue in value.items():
                    if isinstance(subvalue, np.ndarray):
                        raw_data[f"{key}_{subkey}"] = subvalue
        
        if raw_data:
            raw_path = dirs['raw_data'] / f"{filename}_arrays.npz"
            np.savez_compressed(raw_path, **raw_data)
            print(f"Saved raw arrays to {raw_path}")
    
    def generate_comprehensive_report(self, shap_results: Dict) -> Dict:
        """Generate comprehensive analysis report."""
        print("Generating comprehensive SHAP analysis report...")
        
        position_analysis = self.analyze_position_importance(shap_results, save_plots=True)
        aa_analysis = self.analyze_amino_acid_contributions(shap_results, save_plots=True)
        
        report = {
            'analysis_metadata': {
                'analysis_type': shap_results['analysis_type'],
                'num_sequences': len(shap_results['sequences']),
                'sequences': shap_results['sequences']
            },
            'position_analysis': position_analysis,
            'amino_acid_analysis': aa_analysis,
            'summary': {
                'key_findings': "Comprehensive analysis completed",
                'recommendations': "Based on statistical significance testing"
            }
        }
        
        self._save_results(report, "comprehensive_report")
        print("Comprehensive analysis complete!")
        return report
