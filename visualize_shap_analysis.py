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
        """Plot promiscuous position analysis with individual model breakdowns."""
        positions = np.arange(1, 13)
        
        # Extract data from new structure
        prom_stats = analysis['promiscuous_position_statistics']
        individual_stats = analysis['individual_position_statistics']
        
        # Create figure with subplots for promiscuous and individual models
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot 1: Promiscuous model position importance
        prom_means = [prom_stats[f'position_{i}']['mean'] for i in range(1, 13)]
        prom_stds = [prom_stats[f'position_{i}']['std'] for i in range(1, 13)]
        
        ax1.bar(positions, prom_means, yerr=prom_stds, capsize=5, 
                color=SCIENTIFIC_COLORS['plastics']['Promiscuous'], alpha=0.7,
                edgecolor='black', linewidth=0.5)
        ax1.set_xlabel('Peptide Position')
        ax1.set_ylabel('Position Importance')
        ax1.set_title('Promiscuous Model\nPosition Importance')
        ax1.set_xticks(positions)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Individual plastic models
        plastic_colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00']
        width = 0.15
        
        for i, (plastic, color) in enumerate(zip(['PP', 'PE', 'PET', 'PVC', 'Nylon'], plastic_colors)):
            plastic_means = [individual_stats[plastic][f'position_{j}']['mean'] for j in range(1, 13)]
            plastic_stds = [individual_stats[plastic][f'position_{j}']['std'] for j in range(1, 13)]
            
            offset = (i - 2) * width
            ax2.bar(positions + offset, plastic_means, width, yerr=plastic_stds, 
                   capsize=3, label=plastic, color=color, alpha=0.7,
                   edgecolor='black', linewidth=0.5)
        
        ax2.set_xlabel('Peptide Position')
        ax2.set_ylabel('Position Importance')
        ax2.set_title('Individual Plastic Models\nPosition Importance')
        ax2.set_xticks(positions)
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            save_dir = self._setup_directories("promiscuous")
            plt.savefig(save_dir / "position_importance.png", dpi=300, bbox_inches='tight')
        
        plt.show()

    def plot_promiscuous_amino_acids(self, analysis: Dict, save_path: str = None):
        """Plot promiscuous amino acid analysis with individual model breakdowns."""
        # Extract data from new structure
        prom_stats = analysis['promiscuous_aa_statistics']
        individual_stats = analysis['individual_aa_statistics']
        
        amino_acids = ['A', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 
                      'N', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y']
        
        # Create figure with subplots for promiscuous and individual models
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))
        
        # Plot 1: Promiscuous model amino acid importance
        prom_means = [prom_stats[aa]['mean'] for aa in amino_acids]
        prom_stds = [prom_stats[aa]['std'] for aa in amino_acids]
        
        ax1.bar(range(len(amino_acids)), prom_means, yerr=prom_stds, capsize=5, 
                color=SCIENTIFIC_COLORS['plastics']['Promiscuous'], alpha=0.7,
                edgecolor='black', linewidth=0.5)
        ax1.set_xlabel('Amino Acid')
        ax1.set_ylabel('Amino Acid Importance')
        ax1.set_title('Promiscuous Model\nAmino Acid Importance')
        ax1.set_xticks(range(len(amino_acids)))
        ax1.set_xticklabels(amino_acids)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Individual plastic models
        plastic_colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00']
        width = 0.15
        
        for i, (plastic, color) in enumerate(zip(['PP', 'PE', 'PET', 'PVC', 'Nylon'], plastic_colors)):
            plastic_means = [individual_stats[plastic][aa]['mean'] for aa in amino_acids]
            plastic_stds = [individual_stats[plastic][aa]['std'] for aa in amino_acids]
            
            offset = (i - 2) * width
            x_pos = np.arange(len(amino_acids)) + offset
            ax2.bar(x_pos, plastic_means, width, yerr=plastic_stds, 
                   capsize=2, label=plastic, color=color, alpha=0.7,
                   edgecolor='black', linewidth=0.5)
        
        ax2.set_xlabel('Amino Acid')
        ax2.set_ylabel('Amino Acid Importance')
        ax2.set_title('Individual Plastic Models\nAmino Acid Importance')
        ax2.set_xticks(range(len(amino_acids)))
        ax2.set_xticklabels(amino_acids)
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            save_dir = self._setup_directories("promiscuous")
            plt.savefig(save_dir / "amino_acid_importance.png", dpi=300, bbox_inches='tight')
        
        plt.show()

    def plot_pp_pet_positions(self, analysis: Dict, save_path: str = None):
        """Plot PP-PET position analysis with individual model breakdowns."""
        positions = np.arange(1, 13)
        
        # Extract data from new structure
        selectivity_stats = analysis['selectivity_position_statistics']
        pp_stats = analysis['pp_position_statistics']
        pet_stats = analysis['pet_position_statistics']
        
        # Create figure with subplots
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
        
        # Plot 1: Selectivity model (PP-PET difference)
        sel_means = [selectivity_stats[f'position_{i}']['mean'] for i in range(1, 13)]
        sel_stds = [selectivity_stats[f'position_{i}']['std'] for i in range(1, 13)]
        
        ax1.bar(positions, sel_means, yerr=sel_stds, capsize=5, 
                color=SCIENTIFIC_COLORS['plastics']['PP-PET'], alpha=0.7,
                edgecolor='black', linewidth=0.5)
        ax1.set_xlabel('Peptide Position')
        ax1.set_ylabel('Position Importance')
        ax1.set_title('PP-PET Selectivity Model\nPosition Importance')
        ax1.set_xticks(positions)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: PP model
        pp_means = [pp_stats[f'position_{i}']['mean'] for i in range(1, 13)]
        pp_stds = [pp_stats[f'position_{i}']['std'] for i in range(1, 13)]
        
        ax2.bar(positions, pp_means, yerr=pp_stds, capsize=5, 
                color=SCIENTIFIC_COLORS['plastics']['PP'], alpha=0.7,
                edgecolor='black', linewidth=0.5)
        ax2.set_xlabel('Peptide Position')
        ax2.set_ylabel('Position Importance')
        ax2.set_title('PP Model\nPosition Importance')
        ax2.set_xticks(positions)
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: PET model
        pet_means = [pet_stats[f'position_{i}']['mean'] for i in range(1, 13)]
        pet_stds = [pet_stats[f'position_{i}']['std'] for i in range(1, 13)]
        
        ax3.bar(positions, pet_means, yerr=pet_stds, capsize=5, 
                color=SCIENTIFIC_COLORS['plastics']['PET'], alpha=0.7,
                edgecolor='black', linewidth=0.5)
        ax3.set_xlabel('Peptide Position')
        ax3.set_ylabel('Position Importance')
        ax3.set_title('PET Model\nPosition Importance')
        ax3.set_xticks(positions)
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            save_dir = self._setup_directories("pp_pet_selective")
            plt.savefig(save_dir / "position_importance.png", dpi=300, bbox_inches='tight')
        
        plt.show()

    def plot_pp_pet_amino_acids(self, analysis: Dict, save_path: str = None):
        """Plot PP-PET amino acid analysis with individual model breakdowns."""
        # Extract data from new structure
        selectivity_stats = analysis['selectivity_aa_statistics']
        pp_stats = analysis['pp_aa_statistics']
        pet_stats = analysis['pet_aa_statistics']
        
        amino_acids = ['A', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 
                      'N', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y']
        
        # Create figure with subplots
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))
        
        # Plot 1: Selectivity model (PP-PET difference)
        sel_means = [selectivity_stats[aa]['mean'] for aa in amino_acids]
        sel_stds = [selectivity_stats[aa]['std'] for aa in amino_acids]
        
        ax1.bar(range(len(amino_acids)), sel_means, yerr=sel_stds, capsize=5, 
                color=SCIENTIFIC_COLORS['plastics']['PP-PET'], alpha=0.7,
                edgecolor='black', linewidth=0.5)
        ax1.set_xlabel('Amino Acid')
        ax1.set_ylabel('Amino Acid Importance')
        ax1.set_title('PP-PET Selectivity Model\nAmino Acid Importance')
        ax1.set_xticks(range(len(amino_acids)))
        ax1.set_xticklabels(amino_acids)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: PP model
        pp_means = [pp_stats[aa]['mean'] for aa in amino_acids]
        pp_stds = [pp_stats[aa]['std'] for aa in amino_acids]
        
        ax2.bar(range(len(amino_acids)), pp_means, yerr=pp_stds, capsize=5, 
                color=SCIENTIFIC_COLORS['plastics']['PP'], alpha=0.7,
                edgecolor='black', linewidth=0.5)
        ax2.set_xlabel('Amino Acid')
        ax2.set_ylabel('Amino Acid Importance')
        ax2.set_title('PP Model\nAmino Acid Importance')
        ax2.set_xticks(range(len(amino_acids)))
        ax2.set_xticklabels(amino_acids)
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: PET model
        pet_means = [pet_stats[aa]['mean'] for aa in amino_acids]
        pet_stds = [pet_stats[aa]['std'] for aa in amino_acids]
        
        ax3.bar(range(len(amino_acids)), pet_means, yerr=pet_stds, capsize=5, 
                color=SCIENTIFIC_COLORS['plastics']['PET'], alpha=0.7,
                edgecolor='black', linewidth=0.5)
        ax3.set_xlabel('Amino Acid')
        ax3.set_ylabel('Amino Acid Importance')
        ax3.set_title('PET Model\nAmino Acid Importance')
        ax3.set_xticks(range(len(amino_acids)))
        ax3.set_xticklabels(amino_acids)
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            save_dir = self._setup_directories("pp_pet_selective")
            plt.savefig(save_dir / "amino_acid_importance.png", dpi=300, bbox_inches='tight')
        
        plt.show()