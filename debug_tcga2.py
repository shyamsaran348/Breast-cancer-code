import pandas as pd
import json
import config

with open('artifacts/column_mapping_tcga.json', 'r') as f: map_tcga = json.load(f)

clin = pd.read_csv(config.TCGA_CLINICAL_PATH, sep='\t', comment='#')
if clin.empty or len(clin.columns) < 2: clin = pd.read_csv(config.TCGA_CLINICAL_PATH, sep='\t')

if 'PATIENT_ID' in clin.columns:
    clin = clin.set_index('PATIENT_ID')

rename_dict = {raw_col: std_col for std_col, raw_col in map_tcga.items() if raw_col is not None}
clin = clin.rename(columns=rename_dict)

print("Available clinical columns:")
print([c for c in clin.columns if c in config.CLINICAL_COLS + ['OS_MONTHS', 'OS_STATUS', 'RFS_STATUS']])

def parse_recurrence(x):
    if pd.isna(x): return np.nan
    s = str(x).strip().upper()
    if s in ['1', 'YES', 'RELAPSED', 'RECURRENCE', '1:RECURRED']: return 1
    if s in ['0', 'NO', 'DISEASEFREE', 'NO RECURRENCE', '0:NOT RECURRED', '0:DISEASEFREE']: return 0
    if '1:' in s: return 1
    if '0:' in s: return 0
    return np.nan

if 'RFS_STATUS' in clin.columns:
    rec = clin['RFS_STATUS'].apply(parse_recurrence)
    print("Recurrence not null:", rec.notna().sum())
else:
    print("RFS_STATUS missing!")
    
