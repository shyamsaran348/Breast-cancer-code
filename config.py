import random
import numpy as np
import torch
import os

METABRIC_CLINICAL_PATH = "data/brca_metabric/data_clinical_patient.txt"
METABRIC_EXPRESSION_PATH = "data/brca_metabric/data_mrna_illumina_microarray.txt"
TCGA_CLINICAL_PATH = "data/brca_tcga_pan_can_atlas_2018/data_clinical_patient.txt"
TCGA_EXPRESSION_PATH = "data/brca_tcga_pan_can_atlas_2018/data_mrna_seq_v2_rsem.txt"

METABRIC_OS_TIME_UNIT = "months"
TCGA_OS_TIME_UNIT = "days"

CLINICAL_COLS = [
    'AGE_AT_DIAGNOSIS', 'NPI', 'LYMPH_NODES_EXAMINED_POSITIVE', 
    'ER_STATUS', 'PR_STATUS', 'HER2_STATUS',
    'CHEMOTHERAPY', 'HORMONE_THERAPY', 'RADIO_THERAPY'
]

GENOMIC_COLS = [
    'MKI67', 'ESR1', 'ERBB2', 'TP53', 'PIK3CA', 'PTEN', 'BRCA1', 'BRCA2', 
    'CDH1', 'VIM', 'EGFR', 'FGFR1', 'PGR', 'GATA3', 'ERBB3', 'MDM2', 
    'ATM', 'AKT1', 'RB1', 'E2F1'
]

N_CLINICAL = len(CLINICAL_COLS)
N_GENOMIC = len(GENOMIC_COLS)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
