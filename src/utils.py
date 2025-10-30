import pandas as pd
import numpy as np

def load_data(path):
    return pd.read_csv(path)

def split_features_target(df, target='Premium Amount'):
    X = df.drop(columns=[target])
    y = df[target]
    return X, y
