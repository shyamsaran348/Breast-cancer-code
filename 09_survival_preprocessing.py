import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import config

config.set_seed()

os.makedirs('artifacts/survival_data', exist_ok=True)

print("1. Loading Clinical Data...")
df_clin_meta = pd.read_csv(config.METABRIC_CLINICAL_PATH, sep='\t', skiprows=4)
df_clin_tcga = pd.read_csv(config.TCGA_CLINICAL_PATH, sep='\t', skiprows=4)

print("2. Harmonizing Survival Endpoints...")
# METABRIC
df_clin_meta['time'] = pd.to_numeric(df_clin_meta['OS_MONTHS'], errors='coerce')
df_clin_meta['event'] = df_clin_meta['OS_STATUS'].apply(lambda x: 1 if str(x).startswith('1') or 'DECEASED' in str(x).upper() else 0)

# TCGA
df_clin_tcga['time'] = pd.to_numeric(df_clin_tcga['OS_MONTHS'], errors='coerce')
df_clin_tcga['event'] = df_clin_tcga['OS_STATUS'].apply(lambda x: 1 if str(x).startswith('1') or 'DECEASED' in str(x).upper() else 0)

# Drop missing survival
df_clin_meta = df_clin_meta.dropna(subset=['time', 'event'])
df_clin_tcga = df_clin_tcga.dropna(subset=['time', 'event'])

print("3. Extracting Clinical Features...")
def extract_clinical(df, cohort='METABRIC'):
    features = pd.DataFrame(index=df.index)
    
    if cohort == 'METABRIC':
        features['AGE'] = pd.to_numeric(df['AGE_AT_DIAGNOSIS'], errors='coerce')
        features['TUMOR_SIZE'] = pd.to_numeric(df['TUMOR_SIZE'], errors='coerce') if 'TUMOR_SIZE' in df.columns else 0
        features['LYMPH_NODES'] = pd.to_numeric(df['LYMPH_NODES_EXAMINED_POSITIVE'], errors='coerce')
        features['ER'] = df['ER_IHC'].apply(lambda x: 1 if str(x).upper() == 'POSITIVE' else 0)
        features['PR'] = df['PR_STATUS'].apply(lambda x: 1 if str(x).upper() == 'POSITIVE' else 0) if 'PR_STATUS' in df.columns else 0
        features['HER2'] = df['HER2_SNP6'].apply(lambda x: 1 if str(x).upper() in ['GAIN', 'AMPLIFIED', 'POSITIVE'] else 0)
        features['CHEMO'] = df['CHEMOTHERAPY'].apply(lambda x: 1 if str(x).upper() in ['YES', '1'] else 0)
        features['HORMONE'] = df['HORMONE_THERAPY'].apply(lambda x: 1 if str(x).upper() in ['YES', '1'] else 0)
        features['PATIENT_ID'] = df['PATIENT_ID']
    else:
        features['AGE'] = pd.to_numeric(df['AGE'], errors='coerce')
        features['TUMOR_SIZE'] = 0 # TCGA doesn't have direct size in same col
        features['LYMPH_NODES'] = 0 # TCGA encodes in stage
        features['ER'] = df['ER_STATUS_BY_IHC'].apply(lambda x: 1 if str(x).upper() == 'POSITIVE' else 0) if 'ER_STATUS_BY_IHC' in df.columns else 0
        features['PR'] = df['PR_STATUS_BY_IHC'].apply(lambda x: 1 if str(x).upper() == 'POSITIVE' else 0) if 'PR_STATUS_BY_IHC' in df.columns else 0
        features['HER2'] = df['IHC_HER2'].apply(lambda x: 1 if str(x).upper() in ['POSITIVE', 'EQUIVOCAL'] else 0) if 'IHC_HER2' in df.columns else 0
        features['CHEMO'] = 0 # Not easily accessible in TCGA clinical
        features['HORMONE'] = 0
        features['PATIENT_ID'] = df['PATIENT_ID']

    return features, df[['time', 'event', 'PATIENT_ID']]

X_clin_meta, y_meta = extract_clinical(df_clin_meta, 'METABRIC')
X_clin_tcga, y_tcga = extract_clinical(df_clin_tcga, 'TCGA')

print("4. Loading Genomic Data...")
df_gen_meta = pd.read_csv(config.METABRIC_EXPRESSION_PATH, sep='\t').set_index('Hugo_Symbol').T
# Drop Entrez_Gene_Id row if it exists
if 'Entrez_Gene_Id' in df_gen_meta.index:
    df_gen_meta = df_gen_meta.drop('Entrez_Gene_Id')

df_gen_tcga = pd.read_csv(config.TCGA_EXPRESSION_PATH, sep='\t').set_index('Hugo_Symbol').T
if 'Entrez_Gene_Id' in df_gen_tcga.index:
    df_gen_tcga = df_gen_tcga.drop('Entrez_Gene_Id')

# Align genes
common_genes = list(set(config.GENOMIC_COLS).intersection(df_gen_meta.columns).intersection(df_gen_tcga.columns))
print(f"Using {len(common_genes)} intersecting genes from config.")

df_gen_meta = df_gen_meta[common_genes]
df_gen_tcga = df_gen_tcga[common_genes]

# Fix TCGA Barcodes (TCGA-XX-XXXX-01A... -> TCGA-XX-XXXX)
df_gen_tcga.index = df_gen_tcga.index.str[:12]
df_gen_tcga = df_gen_tcga[~df_gen_tcga.index.duplicated(keep='first')]

# Merge Clinical and Genomic
X_meta = pd.merge(X_clin_meta, df_gen_meta, left_on='PATIENT_ID', right_index=True, how='inner')
y_meta = y_meta[y_meta['PATIENT_ID'].isin(X_meta['PATIENT_ID'])]

X_tcga = pd.merge(X_clin_tcga, df_gen_tcga, left_on='PATIENT_ID', right_index=True, how='inner')
y_tcga = y_tcga[y_tcga['PATIENT_ID'].isin(X_tcga['PATIENT_ID'])]

X_meta = X_meta.drop('PATIENT_ID', axis=1)
y_meta = y_meta.drop('PATIENT_ID', axis=1)
X_tcga = X_tcga.drop('PATIENT_ID', axis=1)
y_tcga = y_tcga.drop('PATIENT_ID', axis=1)

print("5. Train/Val Split (METABRIC) & Leak-Free Imputation/Scaling...")
X_train, X_val, y_train, y_val = train_test_split(X_meta, y_meta, test_size=0.2, random_state=42)

# Clinical Imputation
N_CLIN = 8
clin_imputer = SimpleImputer(strategy='median')
X_train.iloc[:, :N_CLIN] = clin_imputer.fit_transform(X_train.iloc[:, :N_CLIN])
X_val.iloc[:, :N_CLIN] = clin_imputer.transform(X_val.iloc[:, :N_CLIN])
X_tcga.iloc[:, :N_CLIN] = clin_imputer.transform(X_tcga.iloc[:, :N_CLIN])

# Genomic Imputation & Scaling
gen_imputer = SimpleImputer(strategy='mean')
X_train.iloc[:, N_CLIN:] = gen_imputer.fit_transform(X_train.iloc[:, N_CLIN:])
X_val.iloc[:, N_CLIN:] = gen_imputer.transform(X_val.iloc[:, N_CLIN:])
X_tcga.iloc[:, N_CLIN:] = gen_imputer.transform(X_tcga.iloc[:, N_CLIN:])

gen_scaler = StandardScaler()
X_train.iloc[:, N_CLIN:] = gen_scaler.fit_transform(X_train.iloc[:, N_CLIN:])
X_val.iloc[:, N_CLIN:] = gen_scaler.transform(X_val.iloc[:, N_CLIN:])

# Protocol A: Shared Scaling (Apply METABRIC scaler to TCGA)
X_tcga_protocol_a = X_tcga.copy()
X_tcga_protocol_a.iloc[:, N_CLIN:] = gen_scaler.transform(X_tcga_protocol_a.iloc[:, N_CLIN:])

# Protocol B: Cohort-Specific Scaling (BATCH FIX: Re-standardize TCGA to its own distribution)
X_tcga_protocol_b = X_tcga.copy()
tcga_gen_scaler = StandardScaler()
X_tcga_protocol_b.iloc[:, N_CLIN:] = tcga_gen_scaler.fit_transform(X_tcga_protocol_b.iloc[:, N_CLIN:])

print("6. Saving Artifacts...")
np.save('artifacts/survival_data/X_train.npy', X_train.values)
np.save('artifacts/survival_data/X_val.npy', X_val.values)
np.save('artifacts/survival_data/X_tcga.npy', X_tcga_protocol_b.values)
np.save('artifacts/survival_data/X_tcga_protocol_a.npy', X_tcga_protocol_a.values)

# Save y as structured array for scikit-survival compatibility
def to_structured(y_df):
    y_df['event'] = y_df['event'].astype(bool)
    y_df['time'] = y_df['time'].astype(np.float32)
    return np.array(list(zip(y_df['event'], y_df['time'])), dtype=[('event', '?'), ('time', '<f4')])

np.save('artifacts/survival_data/y_train.npy', to_structured(y_train))
np.save('artifacts/survival_data/y_val.npy', to_structured(y_val))
np.save('artifacts/survival_data/y_tcga.npy', to_structured(y_tcga))

print("Preprocessing Complete!")
print(f"Train Shape: {X_train.shape}, Val Shape: {X_val.shape}, TCGA Shape: {X_tcga.shape}")
