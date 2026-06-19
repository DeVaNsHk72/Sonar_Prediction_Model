# Sonar Rock vs. Mine Prediction

A machine learning project that classifies sonar signals as bouncing off either a **rock (R)** or a **mine (M)**, using a Logistic Regression model trained on the classic UCI Sonar dataset.

## Overview

When a submarine or a mine-detection system sends out a sonar pulse, the returning signal differs depending on the surface it strikes. This project uses 60 sonar frequency-band readings to predict whether an object on the seabed is a harmless **rock** or a potentially dangerous **mine**.

## Dataset

- **File:** [dataset.csv](dataset.csv)
- **Samples:** 208 observations
- **Features:** 60 numeric values (columns `0`–`59`), each representing the energy of the sonar signal within a particular frequency band, normalized to a range of `0.0`–`1.0`
- **Label:** column `60`
  - `R` — Rock
  - `M` — Mine

The dataset is the well-known [Connectionist Bench (Sonar, Mines vs. Rocks)](https://archive.ics.uci.edu/dataset/151/connectionist+bench+sonar+mines+vs+rocks) dataset.

## Approach

The workflow is implemented in [model.ipynb](model.ipynb):

1. **Load data** with pandas (no header row).
2. **Explore** the data with `.head()` and `.describe()`.
3. **Split** features (`X`) and labels (`Y`).
4. **Train/test split** — 90% training, 10% testing, stratified on the label to preserve the rock/mine ratio.
5. **Train** a `LogisticRegression` model from scikit-learn.
6. **Evaluate** accuracy on the training data.

## Results

| Metric | Score |
| --- | --- |
| Training accuracy | ~83% |

> Note: the test-set evaluation is not yet computed in the notebook — see [Next Steps](#next-steps).

## Getting Started

### Requirements

- Python 3.8+
- numpy
- pandas
- scikit-learn
- jupyter

### Installation

```bash
pip install numpy pandas scikit-learn jupyter
```

### Run

```bash
jupyter notebook model.ipynb
```

Then run the cells top to bottom.

> **Tip:** The notebook currently reads the dataset via an absolute path. For portability, change it to a relative path:
> ```python
> sonar_data = pd.read_csv('dataset.csv', header=None)
> ```

## Project Structure

```
sonar/
├── dataset.csv     # Sonar readings (208 samples × 60 features + label)
├── model.ipynb     # Data loading, training, and evaluation notebook
└── README.md
```

## Next Steps

- Evaluate accuracy on the held-out **test set** to measure generalization.
- Add a **predictive system** that classifies a single new sonar reading.
- Try other models (SVM, Random Forest, KNN) and compare performance.
- Apply feature scaling and cross-validation for more robust results.

## License

This project is for educational purposes.
