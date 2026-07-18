# %% [markdown]
# # Phase 1: Dataset Audit
# Checks for paths, verifies gene presence, and performs semantic column matching.
# Outputs column_mapping.json for downstream use.

# %%
import pandas as pd
import numpy as np
import os
import json
import config

os.makedirs('artifacts', exist_ok=True)

# %% [markdown]
# ## 1. File Path Verification

# %%
files = {
    "METABRIC Clinical": config.METABRIC_CLINICAL_PATH,
    "METABRIC Expression": config.METABRIC_EXPRESSION_PATH,
    "TCGA Clinical": config.TCGA_CLINICAL_PATH,
    "TCGA Expression": config.TCGA_EXPRESSION_PATH
}

print("Checking Dataset Paths:")
for name, path in files.items():
    exists = os.path.exists(path)
    print(f"{name}: {'✅ Found' if exists else '❌ MISSING'} ({path})")

# %% [markdown]
# ## 2. Semantic Column Matching

# %%
# Dictionary of our desired config columns to a list of possible aliases in raw datasets
aliases = {
    'AGE_AT_DIAGNOSIS': ['AGE_AT_DIAGNOSIS', 'AGE', 'AGE_AT_INITIAL_PATHOLOGIC_DIAGNOSIS'],
    'TUMOR_SIZE': ['TUMOR_SIZE', 'TUMOR_STAGE', 'PATHOLOGIC_T'],
    'LYMPH_NODES_EXAMINED_POSITIVE': ['LYMPH_NODES_EXAMINED_POSITIVE', 'NODE_STATUS', 'PATHOLOGIC_N'],
    'NEOPLASM_HISTOLOGIC_GRADE': ['NEOPLASM_HISTOLOGIC_GRADE', 'GRADE', 'TUMOR_GRADE'],
    'ER_STATUS': ['ER_STATUS', 'ER_STATUS_BY_IHC', 'BREAST_CARCINOMA_ESTROGEN_RECEPTOR_STATUS'],
    'PR_STATUS': ['PR_STATUS', 'PR_STATUS_BY_IHC', 'BREAST_CARCINOMA_PROGESTERONE_RECEPTOR_STATUS'],
    'HER2_STATUS': ['HER2_STATUS', 'HER2_STATUS_BY_IHC', 'LAB_PROC_HER2_NEU_IMMUNOHISTOCHEMISTRY_RECEPTOR_STATUS'],
    'CHEMOTHERAPY': ['CHEMOTHERAPY'],
    'HORMONE_THERAPY': ['HORMONE_THERAPY', 'ENDOCRINE_THERAPY'],
    'RADIO_THERAPY': ['RADIO_THERAPY', 'RADIATION_THERAPY'],
    'OS_MONTHS': ['OS_MONTHS', 'OVERALL_SURVIVAL_MONTHS', 'DAYS_TO_DEATH', 'DAYS_TO_LAST_FOLLOWUP'],
    'OS_STATUS': ['OS_STATUS', 'VITAL_STATUS'],
    'RFS_STATUS': ['RFS_STATUS', 'RELAPSE_FREE_STATUS', 'DISEASE_FREE_STATUS'],
}

def map_columns(df_cols):
    mapping = {}
    upper_cols = [c.upper() for c in df_cols]
    for target, alt_list in aliases.items():
        found = False
        for alt in alt_list:
            if alt in upper_cols:
                original_col_name = df_cols[upper_cols.index(alt)]
                mapping[target] = original_col_name
                found = True
                break
        if not found:
            mapping[target] = None
    return mapping

mb_clin_df = pd.read_csv(config.METABRIC_CLINICAL_PATH, sep='\t', comment='#', nrows=5) if os.path.exists(config.METABRIC_CLINICAL_PATH) else pd.DataFrame()
tcga_clin_df = pd.read_csv(config.TCGA_CLINICAL_PATH, sep='\t', comment='#', nrows=5) if os.path.exists(config.TCGA_CLINICAL_PATH) else pd.DataFrame()

map_mb = map_columns(mb_clin_df.columns.tolist()) if not mb_clin_df.empty else {}
map_tcga = map_columns(tcga_clin_df.columns.tolist()) if not tcga_clin_df.empty else {}

with open('artifacts/column_mapping_mb.json', 'w') as f: json.dump(map_mb, f, indent=4)
with open('artifacts/column_mapping_tcga.json', 'w') as f: json.dump(map_tcga, f, indent=4)

print("\nSemantic Mapping Complete. Saved to artifacts/column_mapping_*.json")

# %% [markdown]
# ## 3. True Gene Verification

# %%
def verify_genes(path):
    if not os.path.exists(path): return []
    # Read just the Hugo_Symbol column to save memory
    df = pd.read_csv(path, sep='\t', usecols=['Hugo_Symbol'])
    found = df['Hugo_Symbol'].unique()
    return [g for g in config.GENOMIC_COLS if g in found]

mb_genes = verify_genes(config.METABRIC_EXPRESSION_PATH)
tcga_genes = verify_genes(config.TCGA_EXPRESSION_PATH)

print("\nGene Verification:")
for g in config.GENOMIC_COLS:
    status_mb = "✅" if g in mb_genes else "❌"
    status_tcga = "✅" if g in tcga_genes else "❌"
    print(f"{g:10} | MB: {status_mb} | TCGA: {status_tcga}")

print("\n✅ Dataset Audit Complete.")
