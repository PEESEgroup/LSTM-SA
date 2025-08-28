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
    
    def __init__(self, save_dir: str = None):
        self.save_dir = Path(save_dir) if save_dir else None
        self._setup_plot_style()
    
    def _setup_plot_style(self):
        """Configure matplotlib for manuscript-ready figures."""
        plt.rcParams.update({
            'font.family': 'DejaVu Sans', 'font.size': 20, 'axes.labelsize': 24,
            'axes.titlesize': 26, 'figure.dpi': 300, 'savefig.dpi': 300,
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
        """Plot promiscuous vs aggregated individual plastics (avg with min–max) on one plot."""
        positions = np.arange(1, 13)

        # Extract statistics
        prom_stats = analysis['promiscuous_position_statistics']
        individual_stats = analysis['individual_position_statistics']
        plastics = ['PP', 'PE', 'PET', 'PVC', 'Nylon']

        # Promiscuous means/stds
        prom_means = np.array([prom_stats[f'position_{i}']['mean'] for i in range(1, 13)])
        prom_stds = np.array([prom_stats[f'position_{i}']['std'] for i in range(1, 13)])

        # Aggregate across plastics: mean of means, and min/max of means
        agg_means = []
        agg_mins = []
        agg_maxs = []
        for i in range(1, 13):
            per_plastic_means = [individual_stats[p][f'position_{i}']['mean'] for p in plastics]
            agg_means.append(np.mean(per_plastic_means))
            agg_mins.append(np.min(per_plastic_means))
            agg_maxs.append(np.max(per_plastic_means))
        agg_means = np.array(agg_means)
        agg_mins = np.array(agg_mins)
        agg_maxs = np.array(agg_maxs)

        # Display normalization: normalize by sum for visual comparison
        prom_sum = np.sum(np.abs(prom_means))
        agg_sum = np.sum(np.abs(agg_means))
        
        if prom_sum > 0:
            prom_means_norm = prom_means / prom_sum
            prom_stds_norm = prom_stds / prom_sum
        else:
            prom_means_norm = prom_means
            prom_stds_norm = prom_stds
            
        if agg_sum > 0:
            agg_means_norm = agg_means / agg_sum
            agg_mins_norm = agg_mins / agg_sum
            agg_maxs_norm = agg_maxs / agg_sum
        else:
            agg_means_norm = agg_means
            agg_mins_norm = agg_mins
            agg_maxs_norm = agg_maxs

        # Asymmetric error bars for min–max around the aggregated mean (normalized)
        agg_yerr_norm = np.vstack([agg_means_norm - agg_mins_norm, agg_maxs_norm - agg_means_norm])

        # Plot
        fig, ax = plt.subplots(figsize=(12, 6))
        width = 0.4

        ax.bar(positions - width/2, prom_means_norm, width, yerr=prom_stds_norm, capsize=4,
               color=SCIENTIFIC_COLORS['plastics']['Promiscuous'], alpha=0.8,
               edgecolor='black', linewidth=0.5, label='Promiscuous (mean ± std)')

        ax.bar(positions + width/2, agg_means_norm, width, yerr=agg_yerr_norm, capsize=4,
               color=SCIENTIFIC_COLORS['qualitative'][0], alpha=0.7,
               edgecolor='black', linewidth=0.5, label='Avg (min–max) across all plastics')

        ax.set_xlabel('Peptide Position')
        ax.set_ylabel('Position Importance')
        ax.set_title('Promiscuous vs Aggregated Individual Plastics\nPosition Importance')
        ax.set_xticks(positions)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            save_dir = self._setup_directories("promiscuous")
            plt.savefig(save_dir / "position_importance.png", dpi=300, bbox_inches='tight')

        plt.show()

    def plot_promiscuous_amino_acids(self, analysis: Dict, save_path: str = None):
        """Plot promiscuous vs aggregated individual plastics (avg with min–max) on one plot."""
        # Extract data from new structure
        prom_stats = analysis['promiscuous_aa_statistics']
        individual_stats = analysis['individual_aa_statistics']

        amino_acids = ['A', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 
                      'N', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y']
        plastics = ['PP', 'PE', 'PET', 'PVC', 'Nylon']

        # Promiscuous means/stds
        prom_means = np.array([prom_stats[aa]['mean'] for aa in amino_acids])
        prom_stds = np.array([prom_stats[aa]['std'] for aa in amino_acids])

        # Aggregate across plastics per amino acid
        agg_means = []
        agg_mins = []
        agg_maxs = []
        for aa in amino_acids:
            per_plastic_means = [individual_stats[p][aa]['mean'] for p in plastics]
            agg_means.append(np.mean(per_plastic_means))
            agg_mins.append(np.min(per_plastic_means))
            agg_maxs.append(np.max(per_plastic_means))
        agg_means = np.array(agg_means)
        agg_mins = np.array(agg_mins)
        agg_maxs = np.array(agg_maxs)

        # Display normalization: normalize by sum for visual comparison
        prom_sum = np.sum(np.abs(prom_means))
        agg_sum = np.sum(np.abs(agg_means))
        
        if prom_sum > 0:
            prom_means_norm = prom_means / prom_sum
            prom_stds_norm = prom_stds / prom_sum
        else:
            prom_means_norm = prom_means
            prom_stds_norm = prom_stds
            
        if agg_sum > 0:
            agg_means_norm = agg_means / agg_sum
            agg_mins_norm = agg_mins / agg_sum
            agg_maxs_norm = agg_maxs / agg_sum
        else:
            agg_means_norm = agg_means
            agg_mins_norm = agg_mins
            agg_maxs_norm = agg_maxs
            
        agg_yerr_norm = np.vstack([agg_means_norm - agg_mins_norm, agg_maxs_norm - agg_means_norm])

        # Plot
        x = np.arange(len(amino_acids))
        width = 0.4
        fig, ax = plt.subplots(figsize=(12, 6))

        ax.bar(x - width/2, prom_means_norm, width, yerr=prom_stds_norm, capsize=4,
               color=SCIENTIFIC_COLORS['plastics']['Promiscuous'], alpha=0.8,
               edgecolor='black', linewidth=0.5, label='Promiscuous (mean ± std)')

        ax.bar(x + width/2, agg_means_norm, width, yerr=agg_yerr_norm, capsize=4,
               color=SCIENTIFIC_COLORS['qualitative'][0], alpha=0.7,
               edgecolor='black', linewidth=0.5, label='Avg (min–max) across all plastics')

        ax.set_xlabel('Amino Acid')
        ax.set_ylabel('Amino Acid Importance')
        ax.set_title('Promiscuous vs Aggregated Individual Plastics\nAmino Acid Importance')
        ax.set_xticks(x)
        ax.set_xticklabels(amino_acids)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            save_dir = self._setup_directories("promiscuous")
            plt.savefig(save_dir / "amino_acid_importance.png", dpi=300, bbox_inches='tight')

        plt.show()

    def plot_pp_pet_positions(self, analysis: Dict, save_path: str = None):
        """Plot PP-PET, PP, and PET position importance on one grouped bar plot."""
        positions = np.arange(1, 13)

        # Extract statistics
        selectivity_stats = analysis['selectivity_position_statistics']
        pp_stats = analysis['pp_position_statistics']
        pet_stats = analysis['pet_position_statistics']

        sel_means = np.array([selectivity_stats[f'position_{i}']['mean'] for i in range(1, 13)])
        sel_stds = np.array([selectivity_stats[f'position_{i}']['std'] for i in range(1, 13)])

        pp_means = np.array([pp_stats[f'position_{i}']['mean'] for i in range(1, 13)])
        pp_stds = np.array([pp_stats[f'position_{i}']['std'] for i in range(1, 13)])

        pet_means = np.array([pet_stats[f'position_{i}']['mean'] for i in range(1, 13)])
        pet_stds = np.array([pet_stats[f'position_{i}']['std'] for i in range(1, 13)])

        # Display normalization: normalize by sum for visual comparison
        sel_sum = np.sum(np.abs(sel_means))
        pp_sum = np.sum(np.abs(pp_means))
        pet_sum = np.sum(np.abs(pet_means))
        
        if sel_sum > 0:
            sel_means_norm = sel_means / sel_sum
            sel_stds_norm = sel_stds / sel_sum
        else:
            sel_means_norm = sel_means
            sel_stds_norm = sel_stds
            
        if pp_sum > 0:
            pp_means_norm = pp_means / pp_sum
            pp_stds_norm = pp_stds / pp_sum
        else:
            pp_means_norm = pp_means
            pp_stds_norm = pp_stds
            
        if pet_sum > 0:
            pet_means_norm = pet_means / pet_sum
            pet_stds_norm = pet_stds / pet_sum
        else:
            pet_means_norm = pet_means
            pet_stds_norm = pet_stds

        # Plot grouped bars
        fig, ax = plt.subplots(figsize=(12, 6))
        width = 0.28

        ax.bar(positions - width, sel_means_norm, width, yerr=sel_stds_norm, capsize=4,
               color=SCIENTIFIC_COLORS['plastics']['PP-PET'], alpha=0.8,
               edgecolor='black', linewidth=0.5, label='PP-PET (mean ± std)')

        ax.bar(positions, pp_means_norm, width, yerr=pp_stds_norm, capsize=4,
               color=SCIENTIFIC_COLORS['plastics']['PP'], alpha=0.75,
               edgecolor='black', linewidth=0.5, label='PP (mean ± std)')

        ax.bar(positions + width, pet_means_norm, width, yerr=pet_stds_norm, capsize=4,
               color=SCIENTIFIC_COLORS['plastics']['PET'], alpha=0.75,
               edgecolor='black', linewidth=0.5, label='PET (mean ± std)')

        ax.set_xlabel('Peptide Position')
        ax.set_ylabel('Position Importance')
        ax.set_title('PP-PET Selectivity vs PP and PET\nPosition Importance')
        ax.set_xticks(positions)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            save_dir = self._setup_directories("pp_pet_selective")
            plt.savefig(save_dir / "position_importance.png", dpi=300, bbox_inches='tight')

        plt.show()

    def plot_pp_pet_amino_acids(self, analysis: Dict, save_path: str = None):
        """Plot PP-PET, PP, and PET amino acid importance on one grouped bar plot."""
        # Extract data from new structure
        selectivity_stats = analysis['selectivity_aa_statistics']
        pp_stats = analysis['pp_aa_statistics']
        pet_stats = analysis['pet_aa_statistics']

        amino_acids = ['A', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 
                      'N', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y']

        sel_means = np.array([selectivity_stats[aa]['mean'] for aa in amino_acids])
        sel_stds = np.array([selectivity_stats[aa]['std'] for aa in amino_acids])

        pp_means = np.array([pp_stats[aa]['mean'] for aa in amino_acids])
        pp_stds = np.array([pp_stats[aa]['std'] for aa in amino_acids])

        pet_means = np.array([pet_stats[aa]['mean'] for aa in amino_acids])
        pet_stds = np.array([pet_stats[aa]['std'] for aa in amino_acids])

        # Display normalization: normalize by sum for visual comparison
        sel_sum = np.sum(np.abs(sel_means))
        pp_sum = np.sum(np.abs(pp_means))
        pet_sum = np.sum(np.abs(pet_means))
        
        if sel_sum > 0:
            sel_means_norm = sel_means / sel_sum
            sel_stds_norm = sel_stds / sel_sum
        else:
            sel_means_norm = sel_means
            sel_stds_norm = sel_stds
            
        if pp_sum > 0:
            pp_means_norm = pp_means / pp_sum
            pp_stds_norm = pp_stds / pp_sum
        else:
            pp_means_norm = pp_means
            pp_stds_norm = pp_stds
            
        if pet_sum > 0:
            pet_means_norm = pet_means / pet_sum
            pet_stds_norm = pet_stds / pet_sum
        else:
            pet_means_norm = pet_means
            pet_stds_norm = pet_stds

        # Plot grouped bars
        x = np.arange(len(amino_acids))
        width = 0.28
        fig, ax = plt.subplots(figsize=(12, 6))

        ax.bar(x - width, sel_means_norm, width, yerr=sel_stds_norm, capsize=4,
               color=SCIENTIFIC_COLORS['plastics']['PP-PET'], alpha=0.8,
               edgecolor='black', linewidth=0.5, label='PP-PET (mean ± std)')

        ax.bar(x, pp_means_norm, width, yerr=pp_stds_norm, capsize=4,
               color=SCIENTIFIC_COLORS['plastics']['PP'], alpha=0.75,
               edgecolor='black', linewidth=0.5, label='PP (mean ± std)')

        ax.bar(x + width, pet_means_norm, width, yerr=pet_stds_norm, capsize=4,
               color=SCIENTIFIC_COLORS['plastics']['PET'], alpha=0.75,
               edgecolor='black', linewidth=0.5, label='PET (mean ± std)')

        ax.set_xlabel('Amino Acid')
        ax.set_ylabel('Amino Acid Importance')
        ax.set_title('PP-PET Selectivity vs PP and PET\nAmino Acid Importance')
        ax.set_xticks(x)
        ax.set_xticklabels(amino_acids)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            save_dir = self._setup_directories("pp_pet_selective")
            plt.savefig(save_dir / "amino_acid_importance.png", dpi=300, bbox_inches='tight')

        plt.show()