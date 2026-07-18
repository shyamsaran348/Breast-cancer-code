import pandas as pd
import numpy as np
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier
import warnings
import config

warnings.filterwarnings('ignore')
config.set_seed()

os.makedirs('artifacts', exist_ok=True)
os.makedirs('paper_assets/tables/table1_dataset', exist_ok=True)
os.makedirs('paper_assets/tables/supplementary', exist_ok=True)

# Load Mappings
with open('artifacts/column_mapping_mb.json', 'r') as f: map_mb = json.load(f)
with open('artifacts/column_mapping_tcga.json', 'r') as f: map_tcga = json.load(f)

def derive_ihc_subtype(er, pr, her2):
    try:
        er, her2 = int(er), int(her2)
        pr = int(pr) if pd.notna(pr) and str(pr).lower() != 'nan' else 0
        if (er == 1 or pr == 1) and her2 == 0: return 0  # LumA
        if (er == 1 or pr == 1) and her2 == 1: return 1  # LumB
        if er == 0 and pr == 0 and her2 == 1:  return 2  # HER2-enriched
        if er == 0 and pr == 0 and her2 == 0:  return 3  # TNBC
    except:
        pass
    return np.nan

def parse_recurrence(x):
    if pd.isna(x): return np.nan
    s = str(x).strip().upper()
    if s in ['1', 'YES', 'RELAPSED', 'RECURRENCE', '1:RECURRED']: return 1
    if s in ['0', 'NO', 'DISEASEFREE', 'NO RECURRENCE', '0:NOT RECURRED', '0:DISEASEFREE']: return 0
    if '1:' in s: return 1
    if '0:' in s: return 0
    return np.nan

def standardize_columns(df, mapping_dict):
    rename_dict = {raw_col: std_col for std_col, raw_col in mapping_dict.items() if raw_col is not None}
    df = df.rename(columns=rename_dict)
    for std_col in config.CLINICAL_COLS + ['OS_MONTHS', 'OS_STATUS', 'RFS_STATUS']:
        if std_col not in df.columns:
            df[std_col] = np.nan
    return df

def match_patient_ids(clin_df, expr_df, dataset_name):
    clin_idx = clin_df.index.astype(str)
    expr_idx = expr_df.index.astype(str)
    
    if dataset_name == "METABRIC":
        expr_idx = expr_idx.str.split('-').str[:2].str.join('-')
        expr_df.index = expr_idx
    elif dataset_name == "TCGA":
        expr_idx = expr_idx.str.split('-').str[:3].str.join('-')
        expr_df.index = expr_idx
        expr_df = expr_df[~expr_df.index.duplicated(keep='first')]

    common_idx = clin_idx.intersection(expr_df.index)
    match_report = {
        'Dataset': dataset_name,
        'Clinical_Total': len(clin_idx),
        'Expression_Total': len(expr_df.index),
        'Successfully_Matched': len(common_idx)
    }
    return common_idx, match_report

def process_dataset(clin_path, expr_path, mapping_dict, dataset_name, time_unit):
    if not os.path.exists(clin_path) or not os.path.exists(expr_path):
        return pd.DataFrame(), None
        
    clin = pd.read_csv(clin_path, sep='\t', comment='#')
    if clin.empty or len(clin.columns) < 2: clin = pd.read_csv(clin_path, sep='\t')
    
    expr = pd.read_csv(expr_path, sep='\t')
    
    # Load ALL Genes
    if 'Hugo_Symbol' in expr.columns:
        if 'Entrez_Gene_Id' in expr.columns:
            expr = expr.drop(columns=['Entrez_Gene_Id'])
        # Optional: remove duplicate Hugo_Symbols safely if any
        expr = expr.drop_duplicates(subset=['Hugo_Symbol'])
        expr = expr.set_index('Hugo_Symbol').T
    else:
        if 'Unnamed: 0' in expr.columns:
            expr = expr.set_index('Unnamed: 0')
        elif 'Sample' in expr.columns:
            expr = expr.set_index('Sample')
        
    if 'PATIENT_ID' in clin.columns:
        clin = clin.set_index('PATIENT_ID')
    
    clin = standardize_columns(clin, mapping_dict)
    
    for col in ['ER_STATUS', 'PR_STATUS', 'HER2_STATUS']: clin[col] = clin[col].apply(lambda x: 1 if str(x).upper() in ['POSITIVE', '+', '1'] else (0 if pd.notna(x) else np.nan))
    for col in ['CHEMOTHERAPY', 'HORMONE_THERAPY', 'RADIO_THERAPY']:
        if col in clin.columns:
            clin[col] = clin[col].apply(lambda x: 1 if str(x).upper() in ['YES', '1', 'TRUE'] else (0 if str(x).upper() in ['NO', '0', 'FALSE'] else np.nan))        
    
    common_idx, match_report = match_patient_ids(clin, expr, dataset_name)
    
    if len(common_idx) == 0:
        print(f"FAILED MATCHING for {dataset_name}")
        return pd.DataFrame(), match_report
        
    combined = pd.concat([clin.loc[common_idx, config.CLINICAL_COLS], expr.loc[common_idx]], axis=1)
    
    combined['y_recurrence'] = clin.loc[common_idx, 'RFS_STATUS'].apply(parse_recurrence)
    os_time_raw = pd.to_numeric(clin.loc[common_idx, 'OS_MONTHS'], errors='coerce')
    if time_unit.lower() == 'days':
        combined['y_survival_time'] = os_time_raw / 30.44
    else:
        combined['y_survival_time'] = os_time_raw
        
    combined['y_survival_event'] = clin.loc[common_idx, 'OS_STATUS'].apply(lambda x: 1 if 'DECEASED' in str(x).upper() or '1:' in str(x) else 0)
    combined['y_subtype'] = clin.loc[common_idx].apply(
        lambda r: derive_ihc_subtype(r['ER_STATUS'], r['PR_STATUS'], r['HER2_STATUS']), axis=1
    )
    
    if dataset_name == "METABRIC":
        combined = combined.dropna(subset=['y_recurrence', 'y_subtype'])
    else:
        combined = combined.dropna(subset=['y_recurrence'])
    
    # Filter out genes that have > 50% missing values
    genomic_cols = [c for c in combined.columns if c not in config.CLINICAL_COLS and c not in ['y_recurrence', 'y_survival_time', 'y_survival_event', 'y_subtype']]
    valid_genes = combined[genomic_cols].dropna(thresh=int(len(combined)*0.5), axis=1).columns.tolist()
    
    final_cols = config.CLINICAL_COLS + valid_genes + ['y_recurrence', 'y_survival_time', 'y_survival_event', 'y_subtype']
    combined = combined[final_cols]
    
    return combined, match_report

print("Loading and Harmonizing Datasets (This may take a moment due to 24k genes)...")
df_mb, rep_mb = process_dataset(config.METABRIC_CLINICAL_PATH, config.METABRIC_EXPRESSION_PATH, map_mb, "METABRIC", config.METABRIC_OS_TIME_UNIT)
df_tcga, rep_tcga = process_dataset(config.TCGA_CLINICAL_PATH, config.TCGA_EXPRESSION_PATH, map_tcga, "TCGA", config.TCGA_OS_TIME_UNIT)

if len(df_mb) > 0:
    print(f"Data loaded successfully. {df_mb.shape[1]} total columns found.")
    
    genomic_cols = [c for c in df_mb.columns if c not in config.CLINICAL_COLS and c not in ['y_recurrence', 'y_survival_time', 'y_survival_event', 'y_subtype']]
    
    X_mb = df_mb[config.CLINICAL_COLS + genomic_cols]
    y_mb = df_mb[['y_recurrence', 'y_survival_time', 'y_survival_event', 'y_subtype']]
    
    X_train_raw, X_temp, y_train, y_temp = train_test_split(X_mb, y_mb, test_size=0.3, random_state=42, stratify=y_mb['y_recurrence'])
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp['y_recurrence'])
    
    imputer_clin = SimpleImputer(strategy='median')
    imputer_gen = SimpleImputer(strategy='median')
    
    X_train_clin = imputer_clin.fit_transform(X_train_raw[config.CLINICAL_COLS])
    X_train_gen = imputer_gen.fit_transform(X_train_raw[genomic_cols])
    
    # Fast Log Transform
    min_val = np.nanmin(X_train_gen)
    if min_val < 0:
        X_train_gen = np.log2(X_train_gen + 1 - min_val)
    else:
        X_train_gen = np.log2(X_train_gen + 1)
    
    # ---------------------------------------------------------
    # SUPERVISED FEATURE SELECTION (NO LEAKAGE)
    # ---------------------------------------------------------
    if os.path.exists('artifacts/selected_genes.json'):
        print("Loading previously selected genes...")
        with open('artifacts/selected_genes.json', 'r') as f:
            selected_genes = json.load(f)
        top_indices = [genomic_cols.index(g) for g in selected_genes if g in genomic_cols]
    else:
        print("Running XGBoost Feature Selection on Training Set exclusively...")
        xgb_fs = XGBClassifier(n_estimators=100, max_depth=4, random_state=42, n_jobs=-1, eval_metric='logloss')
        xgb_fs.fit(X_train_gen, y_train['y_recurrence'])
        
        importances = xgb_fs.feature_importances_
        TOP_K = 300
        top_indices = np.argsort(importances)[::-1][:TOP_K]
        
        selected_genes = [genomic_cols[i] for i in top_indices]
        with open('artifacts/selected_genes.json', 'w') as f:
            json.dump(selected_genes, f)
            
        print(f"✅ Selected Top {TOP_K} predictive genes.")
    
    X_train_gen = X_train_gen[:, top_indices]
    # ---------------------------------------------------------
    
    # Clinical scaling fix: only scale continuous columns
    cont_cols = ['AGE_AT_DIAGNOSIS', 'TUMOR_SIZE', 'LYMPH_NODES_EXAMINED_POSITIVE']
    cont_indices = [config.CLINICAL_COLS.index(c) for c in cont_cols if c in config.CLINICAL_COLS]
    
    scaler_clin = StandardScaler()
    scaler_gen = StandardScaler()
    
    if len(cont_indices) > 0:
        X_train_clin[:, cont_indices] = scaler_clin.fit_transform(X_train_clin[:, cont_indices])
    X_train_gen = scaler_gen.fit_transform(X_train_gen)
    
    X_train = np.hstack([X_train_clin, X_train_gen])
    
    from imblearn.over_sampling import SMOTE
    print("Applying SMOTE to balance the training recurrence classes...")
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train['y_recurrence'])
    
    # We need to replicate the other targets for the synthetic samples
    # To be safe and simple, we will just copy the original targets, but SMOTE only handles 1 target natively.
    # Actually, for multi-task, synthetic samples don't have valid survival times!
    # If we apply SMOTE, what happens to y_survival_time?
    # Better yet: only oversample for the recurrence loss inside PyTorch using weighted sampling, or manually oversample!
    # Wait, SMOTE creates synthetic points. The synthetic points have no real survival time.
    # So if we use SMOTE, Multi-Task learning on survival will fail on synthetic points!
    # Let's NOT use SMOTE to create fake data for multi-task. We will use Focal Loss in PyTorch instead to handle imbalance!
    
    def process_split(X_raw):
        if len(X_raw) == 0: return np.array([])
        x_c = imputer_clin.transform(X_raw[config.CLINICAL_COLS])
        if len(cont_indices) > 0:
            x_c[:, cont_indices] = scaler_clin.transform(x_c[:, cont_indices])
            
        xg_imp = imputer_gen.transform(X_raw[genomic_cols])
        
        if min_val < 0: xg_imp = np.log2(xg_imp + 1 - min_val)
        else: xg_imp = np.log2(xg_imp + 1)
        
        xg_imp = xg_imp[:, top_indices]
        x_g = scaler_gen.transform(xg_imp)
        return np.hstack([x_c, x_g])
        
    X_val = process_split(X_val_raw)
    X_test = process_split(X_test_raw)
    
    import pickle
    with open('artifacts/scalers.pkl', 'wb') as f:
        pickle.dump((imputer_clin, imputer_gen, scaler_clin, scaler_gen), f)
        
    if len(df_tcga) > 0:
        for c in genomic_cols:
            if c not in df_tcga.columns:
                df_tcga[c] = np.nan
        X_tcga_raw = df_tcga[config.CLINICAL_COLS + genomic_cols]
        y_tcga = df_tcga[['y_recurrence', 'y_survival_time', 'y_survival_event', 'y_subtype']]
    else:
        X_tcga_raw = pd.DataFrame()
        y_tcga = pd.DataFrame()
        
    X_tcga = process_split(X_tcga_raw)

    np.save('artifacts/X_train.npy', X_train)
    np.save('artifacts/X_val.npy', X_val)
    np.save('artifacts/X_test.npy', X_test)
    if len(X_tcga) > 0: np.save('artifacts/X_tcga.npy', X_tcga)
    
    np.save('artifacts/y_train.npy', y_train.values)
    np.save('artifacts/y_val.npy', y_val.values)
    np.save('artifacts/y_test.npy', y_test.values)
    if len(y_tcga) > 0: np.save('artifacts/y_tcga.npy', y_tcga.values)
    
    print(f"✅ Preprocessing and Scaling complete. Final Training Shape: {X_train.shape}")
