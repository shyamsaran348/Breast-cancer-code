import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import config

# Load data directly to mimic the pipeline but with Transductive PCA
df_mb = pd.read_csv(config.METABRIC_CLINICAL_PATH, sep='\t')
# Actually, let's just use the X_train and X_val we already have and combine them for PCA? No, X_train is already subset to 300 genes.
# I need to use the original preprocessing, or I can just tell the user the scientific truth.
