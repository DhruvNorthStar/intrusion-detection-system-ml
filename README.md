# IDS-ML-Project

A Machine Learning-based Intrusion Detection System (IDS) built using the NSL-KDD dataset for a BCA mini project. This project covers end-to-end IDS workflow including data preprocessing, model training, evaluation, explainability, and a Streamlit dashboard for live predictions.

## Project Structure

```text
IDS-ML-Project/
├── data/
│   └── (place KDDTrain+.csv and KDDTest+.csv here)
├── models/
│   └── (trained models, scalers, and generated plots are saved here)
├── notebooks/
│   └── IDS_Analysis.ipynb
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── app.py
├── requirements.txt
└── README.md
```

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/DhruvNorthStar/intrusion-detection-system-ml.git
   cd intrusion-detection-system-ml
   ```
2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Download NSL-KDD Dataset

1. Download NSL-KDD files from one of the standard mirrors (for example, NSL-KDD on Kaggle or university repositories).
2. Place the following files in the `data/` folder:
   - `KDDTrain+.csv`
   - `KDDTest+.csv`

## Run Training

```bash
python src/train.py
```

This command trains:
- Decision Tree
- Random Forest
- Logistic Regression

It also saves:
- model files in `models/`
- preprocessing artifacts (`encoders.joblib`, `scaler.joblib`)

## Run Evaluation

```bash
python src/evaluate.py
```

This command generates:
- per-model confusion matrix images
- `models/comparison.csv`
- `models/accuracy_comparison.png`
- `models/feature_importance.png`

## Launch Dashboard

```bash
streamlit run app.py
```

The dashboard provides:
- model evaluation visualizations
- confusion matrix viewer
- feature importance view
- live intrusion prediction from uploaded CSV

## Open Notebook

```bash
jupyter notebook notebooks/IDS_Analysis.ipynb
```

## Expected Model Performance (Typical)

| Model | Expected Accuracy |
|------|-------------------|
| Random Forest | ~99% |
| Decision Tree | ~97% |
| Logistic Regression | ~93% |

Accuracy can vary slightly depending on dataset source/version and environment.

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn, Plotly
- Streamlit
- Jupyter Notebook

## License

MIT License
