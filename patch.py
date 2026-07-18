import re

with open("01_dataset_audit.py", "r") as f:
    text = f.read()

text = text.replace("'ER_STATUS': ['ER_STATUS', 'ER_STATUS_BY_IHC', 'BREAST_CARCINOMA_ESTROGEN_RECEPTOR_STATUS']",
                    "'ER_STATUS': ['ER_STATUS', 'ER_STATUS_BY_IHC', 'BREAST_CARCINOMA_ESTROGEN_RECEPTOR_STATUS', 'ER_IHC']")
text = text.replace("'PR_STATUS': ['PR_STATUS', 'PR_STATUS_BY_IHC', 'BREAST_CARCINOMA_PROGESTERONE_RECEPTOR_STATUS']",
                    "'PR_STATUS': ['PR_STATUS', 'PR_STATUS_BY_IHC', 'BREAST_CARCINOMA_PROGESTERONE_RECEPTOR_STATUS', 'PR_IHC']")
text = text.replace("'HER2_STATUS': ['HER2_STATUS', 'HER2_STATUS_BY_IHC', 'LAB_PROC_HER2_NEU_IMMUNOHISTOCHEMISTRY_RECEPTOR_STATUS']",
                    "'HER2_STATUS': ['HER2_STATUS', 'HER2_STATUS_BY_IHC', 'LAB_PROC_HER2_NEU_IMMUNOHISTOCHEMISTRY_RECEPTOR_STATUS', 'HER2_SNP6', 'HER2_IHC']")

with open("01_dataset_audit.py", "w") as f:
    f.write(text)

with open("02_preprocessing_pipeline.py", "r") as f:
    p2 = f.read()

p2 = p2.replace("clin = pd.read_csv(clin_path, sep='\\t', comment='#')",
                "clin = pd.read_csv(clin_path, sep='\\t', comment='#')\n    if clin.empty or len(clin.columns) < 2: clin = pd.read_csv(clin_path, sep='\\t', skiprows=4)")

new_subtype_logic = """
def derive_ihc_subtype(er, pr, her2):
    if pd.isna(er) or pd.isna(her2): return np.nan
    try:
        er = int(er)
        her2 = int(her2)
        pr = int(pr) if pd.notna(pr) else 0
        if (er == 1 or pr == 1) and her2 == 0: return 0  # LumA
        if (er == 1 or pr == 1) and her2 == 1: return 1  # LumB
        if er == 0 and pr == 0 and her2 == 1:  return 2  # HER2-enriched
        if er == 0 and pr == 0 and her2 == 0:  return 3  # TNBC
    except:
        pass
    return np.nan
"""
p2 = re.sub(r"def derive_ihc_subtype\(er, pr, her2\):.*?return np\.nan\n", new_subtype_logic.lstrip(), p2, flags=re.DOTALL)

with open("02_preprocessing_pipeline.py", "w") as f:
    f.write(p2)
