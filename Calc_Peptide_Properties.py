#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Aug 27 08:28:37 2024

@author: Michael
"""

from pandas import read_csv
import os
import numpy as np

### MODIFY THE BELOW AS APPROPRIATE
#path = r''          #directory where peptide sequences are
#infile = 'Seqs.csv'                 #file containing peptide sequences
#outfile = 'Peptide_Properties.csv'  #output file containing peptide properties
#seq_col = 'Sequence'                #Column name in infile that contains the peptide sequences 

##### Should not need to change any of the below #####

#parameters
blob_size = 4
max_delta = 1

#amino acid characterization. 0=hydrophobic, 1=hydrophilic
aa_types = { 'R': 1, "H": 1, "K" : 1, "D" : 1, "E" : 1,
             "S" : 1, "T": 1, "N" : 1, "Q" : 1, "C" : 0, 
             "G" : 1, "P" : 0, "A" : 0, "I" : 0, "L" : 0,
             "M": 0, "F" : 0, "W": 0, "Y": 0, "V": 0}

#charges of amino acids
res_charge = {'R' : 1, "H" : 0, "K" : 1, "D" : -1,  "E" : -1,
              "S" : 0, "T" : 0, "N" : 0, "Q" :  0,  "C" :  0, 
              "G" : 0, "P" : 0, "A" : 0, "I" :  0,  "L" :  0,
              "M" : 0, "F" : 0, "W" : 0, "Y" :  0,  "V" :  0}

dict_3to1 = {'ARG': 'R', "HIE": "H", "LYS" : "K", "ASP" : "D", "GLU" : "E",
            "SER" : "S", "THR": "T", "ASN" : "N", "GLN" : "Q", "CYS" : "C", 
            "GLY" : "G", "PRO" : "P", "ALA" : "A", "ILE" : "I", "LEU" : "L",
            "MET":"M", "PHE" : "F", "TRP": "W", "TYR": "Y", "VAL": "V"}

#masses of amino acids (in Daltons)
res_masses = {'R' : 174, "H" : 155, "K" : 146, "D" : 133, "E" : 147,
              "S" : 105, "T" : 119,"N" : 132, "Q" : 146, "C" : 121, 
              "G" : 75, "P" : 115, "A" : 89, "I" : 131, "L" : 131,
              "M" : 149, "F" : 165, "W" : 204,  "Y": 181, "V": 117}

#### START: CamSol solubility parameters ####
CamSol_params = {'A': [0, -0.39, 0.79, 0.7], 
                 'C': [0, 2.25, 0.49, 0.84], 
                 'D': [-1, 3.81, 0.65, 0.68], 
                 'E': [-1, 2.91, 0.97, 0.73], 
                 'F': [0, -2.27, 0.77, 0.98], 
                 'G': [0, 0.05, 0.21, 0.15], 
                 'H': [0, 0.64, 0.8, 0.8], 
                 'I': [0, -1.82, 0.93, 1.0], 
                 'K': [1, 2.77, 0.88, 0.73], 
                 'L': [0, -1.82, 0.98, 0.86], 
                 'M': [0, -0.96, 0.82, 0.82], 
                 'N': [0, 1.91, 0.61, 0.6], 
                 'P': [0, -0.99, 0.17, 0.09], 
                 'Q': [0, 1.3, 0.78, 0.77], 
                 'R': [1, 3.5, 0.95, 0.79], 
                 'S': [0, 1.24, 0.67, 0.67], 
                 'T': [0, 1.0, 0.52, 0.86], 
                 'V': [0, -1.3, 0.75, 1.05], 
                 'W': [0, -2.13, 0.64, 0.86], 
                 'Y': [0, -1.47, 0.73, 0.89]}

#amino acid polarity, as given here: https://doi.org/10.1006/jmbi.2000.3514 (this presumably is the classification used by CamSol, but I don't see this ever specifically stated)
# 1=polar, 2=non-polar, 0=neither
aa_polarity = {'A': 0,
               'C': 0,
               'D': 1,
               'E': 1,
               'F': 2,
               'G': 0,
               'H': 1,
               'I': 2,
               'K': 1,
               'L': 2,
               'M': 2,
               'N': 1,
               'P': 0,
               'Q': 1,
               'R': 1,
               'S': 0,
               'T': 0,
               'V': 2,
               'W': 0,
               'Y': 0}

#CamSol coefficients
#order is coefficients for hydrophobicity, charge, alpha-helix propensity, then beta-sheet propensity
#put in array format for notational convenience in si_individual function
cs_individual_params = np.array([.598, 0.318, 5.77, -4.807]) 

#Camsol parameters used to smooth profile over resiudes
cs_params = {'a_pat': -2.816,
             'a_gk' :0.152,
             'si_cutoff': 0.0}

#parameters to normalize intrinsic solubility values for individual amino acids (don't use these at the moment)
sigma = 0.28067173
mu =1.05122082

#### END: CamSol Parameters #####

def convert_sequence(seq):
    #converts amino acid sequence from three letter per amino acid to one letter per amino acid
    
    pep = ''
    for aa in seq.split():
        if len(aa) == 4:
            aa = aa[1:]
        pep = pep + dict_3to1[aa]
    return(pep)

def calc_charge(seq):
    #calculates net charge of peptide 
    
    return sum([res_charge[aa] for aa in seq])

def calc_mass(seq):
    #calculates net mass of peptide
    
    return sum([res_masses[aa] for aa in seq])

def calc_patchiness(seq):
    #calculates hydrophobic patchiness of peptide using three parameters
    #   -k: defined in the paper 10.1073/pnas.1304749110
    #   -blockiness: measures average size of block (common parameter in polymer physics)
    #   -frac: fraction of hydrophilic residues
    
    seq_len = len(seq)
    
    #calculate fraction hydrophilic
    frac = sum(aa_types[aa] for aa in seq)/seq_len
    sigma_net = (1-2*frac)**2
    
    #calculate k score
    num_patches = seq_len - blob_size + 1
    sigmas = np.empty((num_patches,))
    for i in range(num_patches):
        frac_philic = np.average([aa_types[aa] for aa in seq[i:i+blob_size]])
        frac_phobic = 1 - frac_philic
        sigmas[i] = ((frac_philic - frac_phobic)**2) # /(frac_phobic+frac_philic)
    k = np.average((sigmas-sigma_net)**2)/max_delta
    
    #calculate blockiness 
    blocks = []
    cur_type = aa_types[seq[0]]
    length=1
    for aa in seq[1:]:
        if aa_types[aa] == cur_type:
            length += 1
        else:
            blocks.append(length)
            cur_type = aa_types[aa]
            length = 1
    blocks.append(length)
    blockiness = np.average(blocks)
    
    return frac, k, blockiness

#### START OF:  CamSol functions  #####
#   - CamSol Score measure predicted peptide solubility. Higher score = higher predicted solubility in water

def si_individual_calc(pep_params):
    return np.matmul(cs_individual_params, pep_params)

def I_gk_calc(charges, seq_len):
    I_gk = np.zeros((seq_len,))
    for i in range(seq_len):
        I_gk[i] = np.sum(charges[max(0,i-5):min(seq_len,i+5)] *   
             np.array([np.exp(-(j**4)/200) for j in range(max(0,i-5), min(seq_len, i+5))]))
    return I_gk

def I_pat_calc(seq, seq_len):
    types = np.array([aa_polarity[aa] for aa in seq])
    I_pat = np.zeros(seq_len)
    for i in range(2,seq_len-2):
        #do simple check for pattern: sum over 5 residue window needs to be either 7 or 8 for alternating hydrophobic/hydrophilic
        pattern_sum = sum(types[i-2:i+2])
        if pattern_sum == 7 or pattern_sum == 8:
            #now do more rigorous check to see if alternating pattern is found. 
            #Note that there are only two sets of sums possible to have pattern; if statement below checks if either of two sums is found
            pat1 = types[i-2]+types[i]+types[i+2]
            pat2 = types[i-1]+types[i+1]
            if (pat1 == 3 and pat2 == 4) or (pat1 == 6 and pat2 == 2):
                I_pat[i] = 1
    return I_pat

def si_smooth_calc(seq, pep_params, si_individual, seq_len):
    I_gk = I_gk_calc(pep_params[0,:], seq_len)
    I_pat = I_pat_calc(seq, seq_len)
    Si_window = np.array([(1/(min(seq_len, i+3) - max(0, i-3))) * sum(si_individual[max(0, i-3):min(seq_len, i+3)]) for i in range(seq_len)])
    return Si_window + cs_params['a_pat']*I_pat + cs_params['a_gk']*I_gk

def net_solubility_calc(si_smooth):
    si_smooth_masked = si_smooth[abs(si_smooth) > cs_params['si_cutoff']]
    return np.average(si_smooth_masked)

def calc_CamSol(seq):
    seq_len = len(seq)
    
    #parameters for peptide given its sequence
    charges = np.array([CamSol_params[aa][0] for aa in seq])
    phobs = np.array([CamSol_params[aa][1] for aa in seq])
    alphas = np.array([CamSol_params[aa][2] for aa in seq])
    betas = np.array([CamSol_params[aa][3] for aa in seq])
    
    #store values in matrix for ease of calculation
    pep_params = np.stack([charges,phobs, alphas, betas])

    #get initial amino acid si values, excluding neighboring residues
    si_individual = si_individual_calc(pep_params)
    
    #smooth si values based on amino acids nearby in sequence
    si_smooth = si_smooth_calc(seq, pep_params, si_individual, seq_len)
    
    #get net solubility of peptide
    CamSol_Score = net_solubility_calc(si_smooth)
    
    #return value - you did it!!
    return CamSol_Score

#### END OF:  CamSol functions  #####

### START OF MAIN PROGRAM

#read in the peptide sequences
#seqs = read_csv(os.path.join(path, infile), header=None)[0].to_numpy()
#seqs = read_csv(os.path.join(path, infile))[seq_col].to_numpy()
#num_seqs = len(seqs)

def calc_properties(seq):
    #convert amino acid sequence to single letter form, if needed
    if len(seq.split()) > 1:
        seq = convert_sequence(seq)
    props = {}
    
    #calculate peptide properties
    frac, k, blockiness = calc_patchiness(seq)
    mass = calc_mass(seq)
    charge = calc_charge(seq)
    frac_charge = charge/len(seq)
    CamSol = calc_CamSol(seq)
    
    #add values to property dict
    props['Fraction Hydrophilic Residues'] = frac
    props['Fraction Charged Residues'] = frac_charge
    props['k'] = k
    props['Blockiness'] = blockiness
    props['Mass'] = mass
    props['Charge'] = charge
    props['CamSol'] = CamSol
    
    return props

def save_properties(seqs, props_list, path, outfile):
    with open(os.path.join(path, outfile), 'w') as f:
        f.write(f'Sequence,{",".join(list(props_list[0].keys()))}\n')
        for seq, props in zip(seqs, props_list):
            props=",".join([f"{float(val):.3f}" for val in list(props.values())])
            f.write(f'{seq},{props}\n')


#calc_properties(seqs,path,outfile)