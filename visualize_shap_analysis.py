import numpy as np
import matplotlib.pyplot as plt
from typing import Dict
from pathlib import Path

# Scientific color palettes
SCIENTIFIC_COLORS = {
    'plastics': {
        'PP': '#e41a1c', 'PE': '#377eb8', 'PET': '#4daf4a', 
        'PVC': '#984ea3', 'Nylon': '#ff7f00',
        'Promiscuous': '#2c2c2c', 'PP-PET': '#8c564b'
    },
    'qualitative': ['#1b9e77', '#d95f02', '#7570b3', '#e7298a', '#66a61e']
}

class SHAPVisualization:
    """Visualization methods for SHAP analysis results."""
    
    def __init__(self, save_dir: Path = None):
        self.save_dir = save_dir
        self._setup_plot_style()
    
    def _setup_plot_style(self):
        """Configure matplotlib for manuscript-ready figures."""
        plt.rcParams.update({
            'font.family': 'DejaVu Sans', 'font.size': 16, 'axes.labelsize': 18,
            'axes.titlesize': 20, 'figure.dpi': 300, 'savefig.dpi': 300,
            'savefig.format': 'png', 'savefig.bbox': 'tight',
            'axes.grid': False, 'grid.alpha': 0.3,
            'axes.spines.top': False, 'axes.spines.right': False
        })
    
    def _setup_directories(self, analysis_type: str = "default"):
        """Setup visualization directory."""
        if self.save_dir is None:
            self.save_dir = Path("shap_results")
        
        vis_dir = self.save_dir / "visualizations" / analysis_type
        vis_dir.mkdir(exist_ok=True, parents=True)
        return vis_dir
    
    def plot_promiscuous_positions(self, analysis: Dict, save_path: str = None):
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
        ax2.set_ylabel('Difference (Prom - Indiv)')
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
        # Inset legend in upper right
        ax3.legend(loc='upper right', fontsize=9)
        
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
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved to {save_path}")
        else:
            plt.show()
        plt.close()
    
    def plot_pp_pet_positions(self, analysis: Dict, save_path: str = None):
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
        
        ax1.bar(x - width, sel_means, width, label='Selective', 
               color=SCIENTIFIC_COLORS['plastics']['PP-PET'], alpha=0.8)
        ax1.bar(x, pp_means, width, label='PP', 
               color=SCIENTIFIC_COLORS['plastics']['PP'], alpha=0.8)
        ax1.bar(x + width, pet_means, width, label='PET', 
               color=SCIENTIFIC_COLORS['plastics']['PET'], alpha=0.8)
        
        ax1.set_xlabel('Position')
        ax1.set_ylabel('Mean SHAP Importance')
        ax1.set_title('Position Importance')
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
        # Ensure 1D float arrays (handle shapes like (12, 1))
        sel_profile = np.asarray(sel_profile).squeeze().reshape(-1).astype(float)
        pp_profile = np.asarray(pp_profile).squeeze().reshape(-1).astype(float)
        pet_profile = np.asarray(pet_profile).squeeze().reshape(-1).astype(float)
        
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
        selectivity_values = np.abs(sel_profile).reshape(-1).astype(float)
        ax4.bar(positions, selectivity_values, 
               color=SCIENTIFIC_COLORS['plastics']['PP-PET'], alpha=0.7)
        ax4.set_xlabel('Position')
        ax4.set_ylabel('Selectivity Strength')
        ax4.set_title('Position Selectivity Strength')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved to {save_path}")
        else:
            plt.show()
        plt.close()
    
    def plot_single_plastic_positions(self, analysis: Dict, save_path: str = None):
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
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved to {save_path}")
        else:
            plt.show()
        plt.close()
    
    def plot_promiscuous_amino_acids(self, analysis: Dict, save_path: str = None):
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
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved to {save_path}")
        else:
            plt.show()
        plt.close()
    
    def plot_pp_pet_amino_acids(self, analysis: Dict, save_path: str = None):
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
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved to {save_path}")
        else:
            plt.show()
        plt.close()
    
    def plot_single_plastic_amino_acids(self, analysis: Dict, save_path: str = None):
        """Plot single plastic amino acid analysis."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        aa_stats = analysis['amino_acid_statistics']
        plastic_type = analysis['plastic_type']
        aa_ranking = analysis['amino_acid_ranking']
        amino_acids = [aa for aa, _ in aa_ranking]
        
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
        ax2.set_yticks(range(len(amino_acids)))
        ax2.set_yticklabels(amino_acids)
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
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved to {save_path}")
        else:
            plt.show()
        plt.close()