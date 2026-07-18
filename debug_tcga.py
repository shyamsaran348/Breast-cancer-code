import pandas as pd
import json
import config

with open('artifacts/column_mapping_tcga.json', 'r') as f: map_tcga = json.load(f)

clin = pd.read_csv(config.TCGA_CLINICAL_PATH, sep='\t', comment='#')
if clin.empty or len(clin.columns) < 2: clin = pd.read_csv(config.TCGA_CLINICAL_PATH, sep='\t')
expr = pd.read_csv(config.TCGA_EXPRESSION_PATH, sep='\t')

if 'Hugo_Symbol' in expr.columns:
    expr = expr.drop_duplicates(subset=['Hugo_Symbol']).set_index('Hugo_Symbol').T

print("Clin index:", clin.index[:2])
if 'PATIENT_ID' in clin.columns:
    clin = clin.set_index('PATIENT_ID')
print("Clin index:", clin.index[:2])
print("Expr index:", expr.index[:2])

expr_idx = expr.index.astype(str).str.split('-').str[:3].str.join('-')
expr.index = expr_idx
expr = expr[~expr.index.duplicated(keep='first')]

common_idx = clin.index.intersection(expr.index)
print("Common length:", len(common_idx))
