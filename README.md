# RemiGuide

RemiGuide is a web app that estimates a person's risk of diabetes. A chat-style assistant asks
for eight clinical measurements, then a machine learning model returns a risk score, a short
explanation and a downloadable PDF report.

Built as a final year project.

> **Not a medical device.** RemiGuide is a screening and education tool. It does not diagnose
> diabetes and is not a substitute for a clinical assessment by a qualified professional.

## Features

- Conversational assessment that walks the user through each question
- Risk probability with a plain-language explanation of the result
- PDF report of the answers and the result
- Information pages on diabetes types and risk factors
- Light and dark themes

## How it works

The model takes eight features:

| Feature | Description |
|---|---|
| `gender` | Female = 0, Male = 1 |
| `age` | Age in years |
| `hypertension` | 0 = no, 1 = yes |
| `heart_disease` | 0 = no, 1 = yes |
| `smoking_history` | never / no info = 0, not current = 1, ever = 2, former = 3, current = 4 |
| `bmi` | Body mass index |
| `hbA1c_level` | HbA1c (%) |
| `blood_glucose_level` | Blood glucose (mg/dL) |

The model is a **stacking ensemble**. A Random Forest, an XGBoost model and a LightGBM model
each make a prediction, and a Logistic Regression model combines them into a final probability.
A user is flagged as high risk when that probability is **0.94 or higher**.

## Model training

Training is in [`FinalYearProject_NewDataset.ipynb`](FinalYearProject_NewDataset.ipynb), using
[`diabetes_dataset.csv`](diabetes_dataset.csv) (100,000 records; 8.5% diabetic).

1. **Cleaning:** BMI and age are capped at the 5th and 95th percentiles to limit outliers.
2. **Feature selection:** year, location and race columns are dropped; gender and smoking
   history are encoded as numbers.
3. **Split:** 75% training / 25% test, stratified so both sets keep the same diabetic share.
4. **Class imbalance:** there are about 10.8 non-diabetic records for every diabetic one, so each
   base model weights the diabetic class 10.8 times more heavily.
5. **Scaling:** features are standardised with `StandardScaler`. The scaler is saved inside
   `model.pkl` with the model, so the app scales raw user input the same way.
6. **Training:** the stacking ensemble is trained with 5-fold cross-validation.
7. **Threshold tuning:** the decision threshold is chosen from the precision-recall curve to
   reach at least 70% precision and 70% recall on the diabetic class. That gives 0.94.

### Results on the test set (25,000 records)

| Metric | Value |
|---|---|
| Accuracy | 0.970 |
| Balanced accuracy | 0.854 |
| Precision (diabetic) | 0.920 |
| Recall (diabetic) | 0.713 |
| F1-score (diabetic) | 0.804 |
| ROC-AUC | 0.979 |
| Matthews correlation coefficient | 0.795 |

Because only 8.5% of records are diabetic, accuracy on its own flatters the model. Recall is
the more important figure for screening: the model finds about 71% of diabetic cases in the
test set and misses the rest.

HbA1c and blood glucose are the strongest predictors, followed by age and BMI.

## Running the app

Requires Python 3.13 (the version the model was trained with).

```bash
git clone https://github.com/RemiTheFreak/REMIGUIDE.git
cd REMIGUIDE
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Then open <http://localhost:8000>.

To re-run the notebook you'll also need `pandas`, `matplotlib`, `seaborn` and `jupyter`.

## Project structure

```
main.py                              FastAPI app: chat flow, prediction and web page
model.pkl                            Scaler + trained stacking ensemble
FinalYearProject_NewDataset.ipynb    Data cleaning, training and evaluation
diabetes_dataset.csv                 Training data
requirements.txt                     Python dependencies for the app
```

## Tech stack

Python, FastAPI, Uvicorn, scikit-learn, XGBoost, LightGBM, NumPy, joblib
