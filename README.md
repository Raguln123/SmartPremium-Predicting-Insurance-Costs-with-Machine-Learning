## 🧾 **README.md**

```markdown
# 💰 SmartPremium: Predicting Insurance Costs with Machine Learning

## 🧠 Overview
**SmartPremium** is a machine learning project that predicts insurance premiums based on customer demographics, financial, and health-related features.  
The project demonstrates the full ML lifecycle — from data preprocessing and EDA to model training, MLflow tracking, and Streamlit deployment.

---

## 🧩 Skills You’ll Learn
✅ Data Preprocessing & Feature Engineering  
✅ Exploratory Data Analysis (EDA)  
✅ Regression Modeling & Evaluation  
✅ Hyperparameter Tuning  
✅ ML Pipelines & MLflow Integration  
✅ Streamlit for Web App Deployment  
✅ Version Control with Git/GitHub  

---

## 🧮 Problem Statement
Insurance companies use factors like **age, income, health score, and claim history** to decide premiums.  
This project builds an ML model that predicts insurance premiums based on such features.

---

## 🏦 Business Use Cases
💰 **Insurance Companies** – Optimize premium pricing  
📊 **Financial Institutions** – Assess risk for loan approvals  
🏥 **Healthcare Providers** – Estimate future patient costs  
🤖 **Customer Support Systems** – Offer instant premium quotes  

---

## 🧱 Project Folder Structure
```

smartpremium_project/
│
├── app/
│   └── streamlit_app.py          # Streamlit UI for real-time prediction
│
├── data/
│   ├── train.csv                 # Training dataset (user provided)
│   ├── test.csv                  # Test dataset (optional)
│   └── sample_submission.csv     # For Kaggle-style evaluation
│
├── notebooks/
│   └── 01_exploration.ipynb      # EDA notebook
│
├── src/
│   ├── config.py                 # Configuration paths
│   ├── preprocessing.py          # Data preprocessing pipeline
│   ├── utils.py                  # Helper functions
│   ├── train.py                  # Model training script
│   ├── predict.py                # Model inference script
│   └── README_DEV.md             # Developer notes
│
├── models/                       # Trained model storage
├── mlruns/                       # MLflow experiment tracking
├── requirements.txt              # Python dependencies
├── run_train.sh                  # Training shell script
└── README.md                     # This file

````

---

## ⚙️ Installation (macOS)
### 1️⃣ Clone or unzip the project
```bash
cd ~/Downloads
unzip smartpremium_project.zip
cd smartpremium_project
````

### 2️⃣ Create virtual environment

```bash
python3 -m venv venv
```

### 3️⃣ Activate venv

```bash
source venv/bin/activate
```

### 4️⃣ Upgrade pip (recommended)

```bash
pip install --upgrade pip
```

### 5️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🧾 Dataset

Place your dataset files (`train.csv`, `test.csv`) in the `data/` folder.
Ensure your training file includes the **target column**:

```
Premium Amount
```

---

## 🚀 Training the Model

Train the model with:

```bash
python src/train.py --data_path data/train.csv --output_dir models/
```

or simply run the shell script:

```bash
bash run_train.sh
```

After training:

* The model is saved as `models/smartpremium_model.joblib`
* Metrics (RMSE, MAE, R²) are logged in MLflow (`mlruns/` directory)

---

## 📊 Track Experiments using MLflow

Run the MLflow UI locally:

```bash
mlflow ui
```

Then open your browser at:
👉 [http://localhost:5000](http://localhost:5000)

---

## 💻 Running the Streamlit App

Start the app:

```bash
streamlit run app/streamlit_app.py
```

Then visit:
👉 [http://localhost:8501](http://localhost:8501)

### Example Input Fields

* Age
* Gender
* Annual Income
* Health Score
* Previous Claims
* Vehicle Age
* Credit Score
* Insurance Duration

The app will display the predicted **Insurance Premium Amount** instantly.

---

## 📈 Evaluation Metrics

* **RMSE (Root Mean Squared Error)** – Measures model accuracy
* **MAE (Mean Absolute Error)** – Average prediction deviation
* **R² Score** – How well the model explains data variance
* **RMSLE** – For scaled error comparison

---

## 🧰 Tech Stack

| Category            | Tools / Libraries     |
| ------------------- | --------------------- |
| Language            | Python                |
| Data Handling       | Pandas, NumPy         |
| ML Models           | Scikit-Learn, XGBoost |
| Experiment Tracking | MLflow                |
| Deployment          | Streamlit             |
| Version Control     | Git & GitHub          |

---

## 🧑‍💻 Commands Summary

```bash
# 1. Create & activate venv
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train model
python src/train.py --data_path data/train.csv --output_dir models/

# 4. Run app
streamlit run app/streamlit_app.py

# 5. (Optional) Start MLflow UI
mlflow ui
```

---

## 🧩 Notes

* Ensure your dataset column names match the ones listed in `train.py`.
* Modify `numeric_features` and `categorical_features` lists if your dataset changes.
* Use `xgboost.XGBRegressor()` in place of RandomForest for advanced performance.

---

## 🏁 Deliverables

✅ Jupyter Notebook (EDA + Modeling)
✅ MLflow-integrated pipeline
✅ Trained ML model (`joblib`)
✅ Streamlit prediction app
✅ README documentation (this file)

---

## 🪪 License

This project uses a **synthetic dataset** for educational and non-commercial use only.
You are free to modify, extend, and deploy it for learning purposes.

---

