Developer notes:
- Edit numeric_features and categorical_features in src/train.py to match your CSV.
- The pipeline uses OneHotEncoder with sparse=False to keep predict easy.
- To add XGBoost, replace model in train.py with xgboost.XGBRegressor() and tune hyperparameters.
