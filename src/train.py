import argparse
import mlflow
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.pipeline import Pipeline

from src.config import DATA_DIR, MODELS_DIR, MLFLOW_TRACKING_URI, RANDOM_STATE
from src.preprocessing import build_preprocessor
from src.utils import split_features_target, load_data

import os
os.makedirs(MODELS_DIR, exist_ok=True)
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default=str(MODELS_DIR))
    return parser.parse_args()

def evaluate(y_true, y_pred):
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {'rmse': rmse, 'mae': mae, 'r2': r2}

def main():
    args = parse_args()
    df = load_data(args.data_path)

    # Basic feature lists - adjust according to your CSV
    target = 'Premium Amount'
    numeric_features = ['Age','Annual Income','Number of Dependents','Health Score','Vehicle Age','Credit Score','Insurance Duration','Previous Claims']
    categorical_features = [c for c in df.columns if c not in numeric_features + [target]]

    X, y = split_features_target(df, target=target)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

    preprocessor = build_preprocessor(numeric_features, categorical_features)

    model = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])

    with mlflow.start_run():
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        metrics = evaluate(y_test, preds)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipeline, 'model')
        model_path = os.path.join(args.output_dir, 'smartpremium_model.joblib')
        joblib.dump(pipeline, model_path)
        print('Saved model to', model_path)
        print('Metrics:', metrics)

if __name__ == '__main__':
    main()
