<<<<<<< HEAD

# HR Analytics: Job Change Prediction for Data Scientists

A comprehensive data science project analyzing factors influencing job change decisions among data science professionals, implemented using **pure NumPy** from scratch.

---

## Table of Contents

1. [Introduction](#introduction)
2. [Dataset](#dataset)
3. [Method](#method)
4. [Installation & Setup](#installation--setup)
5. [Usage](#usage)
6. [Results](#results)
7. [Project Structure](#project-structure)
8. [Challenges & Solutions](#challenges--solutions)
9. [Future Improvements](#future-improvements)
10. [Contributors](#contributors)
11. [License](#license)

---

## Introduction

### Problem Description

In the competitive field of data science, understanding employee retention and job change behavior is crucial for companies investing in training programs. This project aims to predict whether a data scientist candidate will change jobs after completing training, helping HR departments:

- Optimize recruitment strategies
- Reduce training costs on candidates likely to leave
- Improve employee retention programs
- Better allocate resources for talent development

### Motivation & Real-World Applications

**Business Impact:**

- **Cost Reduction:** Training a data scientist costs $10,000-$50,000. Predicting job changes helps minimize wasted investment.
- **Strategic Planning:** HR can focus retention efforts on high-risk employees.
- **Talent Pipeline:** Companies can better plan for replacement needs.

**Real-World Use Cases:**

- Tech companies with data science training academies
- Recruitment agencies specializing in data science placements
- HR analytics platforms for employee retention

### Project Objectives

1. **Exploratory Data Analysis (EDA):**

   - Identify key factors influencing job change decisions
   - Understand relationships between features and target variable
   - Visualize patterns and insights from the dataset

2. **Data Preprocessing:**

   - Handle missing values using statistical methods
   - Detect and treat outliers
   - Encode categorical variables
   - Scale numerical features

3. **Machine Learning Model:**

   - Implement Logistic Regression from scratch using NumPy
   - Optimize model with regularization techniques
   - Perform cross-validation for robust evaluation
   - Tune hyperparameters using grid search

4. **Model Evaluation & Interpretation:**
   - Assess performance using multiple metrics
   - Identify most important features
   - Provide actionable insights for HR departments

---

## Dataset

### Data Source

**Dataset:** [HR Analytics: Job Change of Data Scientists](https://www.kaggle.com/datasets/arashnic/hr-analytics-job-change-of-data-scientists)

**Source:** Kaggle - HR Analytics Competition

### Dataset Description

The dataset contains information about candidates enrolled in a company's data science training program.

**Size:**

- **Training samples:** 19,158 records
- **Features:** 13 features + 1 target variable
- **File size:** ~2.2 MB

### Features Description

| Feature                  | Type        | Description                                             |
| ------------------------ | ----------- | ------------------------------------------------------- |
| `enrollee_id`            | Integer     | Unique ID for candidate                                 |
| `city`                   | Categorical | City code                                               |
| `city_development_index` | Numerical   | Development index of the city (0-1)                     |
| `gender`                 | Categorical | Gender of candidate                                     |
| `relevent_experience`    | Categorical | Relevant experience (Yes/No)                            |
| `enrolled_university`    | Categorical | Type of university enrollment                           |
| `education_level`        | Ordinal     | Education level                                         |
| `major_discipline`       | Categorical | Major discipline studied                                |
| `experience`             | Ordinal     | Years of experience (<1, 1-20, >20)                     |
| `company_size`           | Ordinal     | Number of employees in current company                  |
| `company_type`           | Categorical | Type of current employer                                |
| `last_new_job`           | Ordinal     | Years since last job change                             |
| `training_hours`         | Numerical   | Training hours completed                                |
| `target`                 | Binary      | **Target:** 1 = Looking for job change, 0 = Not looking |

### Dataset Characteristics

- **Class Imbalance:** ~75% class 0, ~25% class 1
- **Missing Values:** Several features have significant missing data
- **Mixed Data Types:** Combination of numerical, categorical, and ordinal features
- **Real-World Data:** Contains noise and outliers typical of business data

---

## Method

### 1. Data Processing Pipeline

```
Raw Data → Missing Value Handling → Outlier Treatment →
Feature Encoding → Feature Scaling → Train-Test Split
```

#### 1.1. Missing Value Handling

**Numerical Features:**

- Fill with **median** (robust to outliers)

**Categorical Features:**

- Fill with **mode** (most frequent value)

**Implementation (NumPy):**

```python
def get_median_numerical(arr):
    arr_clean = arr[(arr != '') & (arr != 'nan') & (arr != 'None')]
    arr_numeric = arr_clean.astype(float)
    return np.median(arr_numeric)
```

#### 1.2. Outlier Detection & Treatment

**Method:** IQR (Interquartile Range)

**Formula:**

```
IQR = Q3 - Q1
Lower Bound = Q1 - 1.5 × IQR
Upper Bound = Q3 + 1.5 × IQR
```

**Treatment:** Winsorization (capping at boundaries)

**NumPy Implementation:**

```python
def cap_outliers(arr, lower_bound, upper_bound):
    arr_capped = arr.copy()
    arr_capped[arr_capped < lower_bound] = lower_bound
    arr_capped[arr_capped > upper_bound] = upper_bound
    return arr_capped
```

#### 1.3. Feature Encoding

**Label Encoding:** For nominal categorical features
**Ordinal Encoding:** For ordered categorical features (education, experience)

**NumPy Implementation:**

```python
def ordinal_encode(col, order):
    mapping = {val: idx for idx, val in enumerate(order)}
    encoded = np.array([mapping.get(val, -1) for val in col])
    return encoded, mapping
```

#### 1.4. Feature Scaling

**Method:** Z-score Standardization

**Formula:**

```
z = (x - μ) / σ
```

Where:

- `x` = original value
- `μ` = mean
- `σ` = standard deviation

**NumPy Implementation:**

```python
def z_score_standardize(X, feature_mean=None, feature_std=None):
    if feature_mean is None:
        feature_mean = np.mean(X, axis=0)
    if feature_std is None:
        feature_std = np.std(X, axis=0)

    feature_std[feature_std == 0] = 1
    X_standardized = (X - feature_mean) / feature_std

    return X_standardized, feature_mean, feature_std
```

### 2. Machine Learning Algorithm

#### Logistic Regression

**Model Equation:**

```
P(y=1|x) = σ(w^T x + b)
```

Where:

```
σ(z) = 1 / (1 + e^(-z))  (sigmoid function)
```

**Loss Function:** Binary Cross-Entropy with L2 Regularization

```
J(w,b) = -1/m Σ[y_i log(ŷ_i) + (1-y_i)log(1-ŷ_i)] + λ/(2m) ||w||²
```

**Gradient Descent Update:**

```
w := w - α * dJ/dw
b := b - α * dJ/db
```

Where:

```
dJ/dw = 1/m * X^T(ŷ - y) + λ/m * w
dJ/db = 1/m * Σ(ŷ - y)
```

#### NumPy Implementation Highlights

**Sigmoid Function with Numerical Stability:**

```python
def sigmoid(z):
    return np.where(z >= 0,
                   1 / (1 + np.exp(-z)),
                   np.exp(z) / (1 + np.exp(z)))
```

**Training Loop:**

```python
for i in range(num_iterations):
    # Forward pass
    z = np.dot(X, weights) + bias
    y_pred = sigmoid(z)

    # Compute loss
    loss = compute_binary_crossentropy_loss(y, y_pred)

    # Backward pass
    dz = y_pred - y
    dw = (1/m) * np.dot(X.T, dz)
    db = (1/m) * np.sum(dz)

    # Add L2 regularization
    if regularization == 'l2':
        dw += (lambda_reg / m) * weights

    # Update parameters
    weights -= learning_rate * dw
    bias -= learning_rate * db
```

### 3. Model Evaluation

**Metrics:**

- **Accuracy:** Overall correctness
- **Precision:** Correctly predicted job changers / All predicted job changers
- **Recall:** Correctly predicted job changers / All actual job changers
- **F1-Score:** Harmonic mean of precision and recall
- **AUC-ROC:** Area under ROC curve

**Cross-Validation:**

- 5-Fold Cross-Validation for robust performance estimation
- Implemented using pure NumPy

**Hyperparameter Tuning:**

- Grid Search with cross-validation
- Parameters tuned: learning_rate, num_iterations, regularization strength

---

## Installation & Setup

### Prerequisites

- Python 3.8+
- NumPy 1.21+
- Matplotlib 3.5+
- Seaborn 0.12+

### Installation Steps

1. **Clone the repository:**

```bash
git clone https://github.com/your-username/hr-analytics-numpy.git
cd hr-analytics-numpy
```

2. **Create virtual environment (optional but recommended):**

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**

```bash
pip install -r requirements.txt
```

**requirements.txt:**

```
numpy==1.24.3
matplotlib==3.7.1
seaborn==0.12.2
jupyter==1.0.0
```

4. **Download dataset:**

- Download from [Kaggle](https://www.kaggle.com/datasets/arashnic/hr-analytics-job-change-of-data-scientists)
- Place `aug_train.csv` in `data/raw/`

### Project Setup Verification

```bash
python -c "import numpy as np; print('NumPy version:', np.__version__)"
```

---

## Usage

### Running the Complete Pipeline

#### Step 1: Data Exploration

```bash
jupyter notebook notebooks/01_data_exploration.ipynb
```

**What it does:**

- Load and inspect raw data
- Identify missing values and data types
- Analyze target variable distribution
- Answer 5 research questions with visualizations
- Generate insights about factors affecting job changes

**Output:** EDA insights, visualizations

#### Step 2: Data Preprocessing

```bash
jupyter notebook notebooks/02_preprocessing.ipynb
```

**What it does:**

- Handle missing values
- Detect and treat outliers
- Encode categorical features
- Scale numerical features
- Split into train/test sets
- Save processed data

**Output:**

- **Train/Test Split:** `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`
- **Scaled Features:** `X_train_zscore.csv`, `X_test_zscore.csv`
- **Encoded Data:** `X_encoded.csv`, `y_target.csv`
- **Parameters:** `encoding_mappings.json`, `zscore_params.json`
- **Intermediate Steps:**
  - `data_missing_handled.csv` (after filling missing values)
  - `data_outliers_handled.csv` (after treating outliers)
  - `data_feature_engineered.csv` (after feature engineering)

#### Step 3: Model Training & Evaluation

```bash
jupyter notebook notebooks/03_modeling.ipynb
```

**What it does:**

- Train baseline Logistic Regression model
- Perform cross-validation
- Tune hyperparameters with grid search
- Evaluate on test set
- Analyze feature importance
- Save final model

**Output:**

- `processed/logistic_regression_model.json`

### Running Individual Components

**Data Processing Module:**

```python
from src.data_processing import load_csv_with_numpy, z_score_standardize

data, headers = load_csv_with_numpy('data/raw/aug_train.csv')
X_scaled, mean, std = z_score_standardize(X)
```

**Visualization Module:**

```python
from src.visualization import analyze_numerical_feature, plot_confusion_matrix

stats, figs = analyze_numerical_feature(values, target, 'Training Hours')
plot_confusion_matrix(cm, class_names=['No Change', 'Change'])
```

**Model Module:**

```python
from src.models import LogisticRegressionNumPy

model = LogisticRegressionNumPy(learning_rate=0.01, num_iterations=1000)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

---

## Results

### Model Performance

#### Final Model Metrics (Test Set)

| Metric        | Score |
| ------------- | ----- |
| **Accuracy**  | 75.5% |
| **Precision** | 50.8% |
| **Recall**    | 39.2% |
| **F1-Score**  | 44.3% |
| **AUC-ROC**   | 71.7% |

#### Cross-Validation Results (5-Fold)

| Metric    | Mean  | Std Dev |
| --------- | ----- | ------- |
| Accuracy  | 76.6% | ±0.6%   |
| Precision | 57.3% | ±2.8%   |
| Recall    | 25.7% | ±1.0%   |
| F1-Score  | 35.4% | ±1.2%   |
| AUC       | 73.1% | ±1.4%   |

### Key Findings

#### Top 5 Most Important Features

1. **City Development Index** (weight: -0.54)
   - Higher development → Lower job change probability
2. **Relevant Experience** (weight: +0.13)
   - Having relevant experience → Higher job change probability
3. **Enrolled University** (weight: -0.13)
   - Currently enrolled → Lower job change probability
4. **Experience Level** (weight: -0.12)
   - More experienced → More stable
5. **Education Level** (weight: -0.11)
   - Higher education → Lower job change probability

### Model Comparison

| Approach               | Accuracy  | F1-Score  |
| ---------------------- | --------- | --------- |
| Baseline (No Tuning)   | 76.7%     | 36.5%     |
| **Final (Tuned + L2)** | **75.5%** | **44.3%** |
| Change                 | -1.2%     | +7.8%     |

### Business Insights

1. **City Development Index is Key:**

   - Candidates from highly developed cities (CDI > 0.9) have 45% higher job change rate
   - Recommendation: Focus retention efforts on metro city employees

2. **Training Paradox:**
   - More training hours correlate with higher job change
   - Likely indicates job-seeking motivation, not causation
3. **Experience Matters:**

   - Mid-level professionals (3-7 years) most likely to change jobs
   - Entry-level (<2 years) and senior (10+ years) more stable

4. **Company Size Effect:**
   - Employees in companies >1000 people: 30% less likely to leave
   - Small startups (<50) have highest turnover risk

---

## Project Structure

```
hr-analytics-numpy/
│
├── README.md                   # Project documentation
├── requirements.txt            # Python dependencies
│
├── data/
│   ├── raw/
│   │   └── aug_train.csv      # Original dataset
│   └── processed/
│       ├── data_feature_engineered.csv
│       ├── data_missing_handled.csv
│       ├── data_outliers_handled.csv
│       ├── encoding_mappings.json
│       ├── logistic_regression_model.json
│       ├── X_encoded.csv
│       ├── X_test_zscore.csv
│       ├── X_test.csv
│       ├── X_train_zscore.csv
│       ├── X_train.csv
│       ├── y_target.csv
│       ├── y_test.csv
│       ├── y_train.csv
│       └── zscore_params.json
│
├── notebooks/
│   ├── 01_data_exploration.ipynb  # EDA and research questions
│   ├── 02_preprocessing.ipynb     # Data cleaning and transformation
│   └── 03_modeling.ipynb          # Model training and evaluation
│
└── src/
    ├── __init__.py
    ├── data_processing.py     # Data loading, cleaning, encoding, scaling
    ├── visualization.py       # Plotting functions for EDA and model eval
    └── models.py              # Logistic Regression implementation

```

### File Descriptions

#### `/src/data_processing.py`

- `load_csv_with_numpy()`: Load CSV using pure NumPy
- `get_median_numerical()`, `get_mode()`: Missing value imputation
- `detect_outliers_iqr()`, `cap_outliers()`: Outlier handling
- `label_encode()`, `ordinal_encode()`: Feature encoding
- `z_score_standardize()`: Feature scaling
- `train_test_split_numpy()`, `k_fold_split()`: Data splitting

#### `/src/visualization.py`

- `analyze_numerical_feature()`: Complete numerical EDA
- `analyze_categorical_feature()`: Complete categorical EDA
- `analyze_binned()`: Binned feature analysis
- `plot_training_history()`: Loss and accuracy curves
- `plot_confusion_matrix()`: Confusion matrix heatmap
- `plot_roc_curve()`: ROC curve with AUC
- `plot_feature_importance()`: Feature weights bar chart
- `plot_correlation_heatmap()`: Feature correlation matrix

#### `/src/models.py`

- `LogisticRegressionNumPy`: Complete implementation from scratch
  - Gradient descent optimization
  - L1/L2 regularization support
  - Training history tracking
- `cross_validate_model()`: K-fold cross-validation
- `grid_search_cv()`: Hyperparameter tuning
- `calculate_metrics()`: Accuracy, precision, recall, F1, AUC
- `calculate_roc_auc()`: ROC curve calculation

---

## Challenges & Solutions

### Challenge 1: Handling Mixed Data Types with Pure NumPy

**Problem:**

- NumPy arrays are homogeneous (single dtype)
- Dataset has integers, floats, and strings mixed
- Cannot directly load mixed-type CSV into NumPy array

**Solution:**

```python
# Load as object dtype, then convert column-by-column
data = np.array(data_lines, dtype=object)

# Identify numerical vs categorical columns
for col in data.T:
    try:
        col.astype(float)  # Test if numerical
        numerical_cols.append(col_name)
    except:
        categorical_cols.append(col_name)
```

**Lesson:** Use `dtype=object` initially, then convert types intelligently per column.

---

### Challenge 2: Numerical Stability in Sigmoid Function

**Problem:**

- Standard sigmoid `1 / (1 + exp(-z))` causes overflow for large negative z
- Results in `RuntimeWarning: overflow encountered in exp`

**Solution:**

```python
def sigmoid(z):
    return np.where(z >= 0,
                   1 / (1 + np.exp(-z)),      # For z >= 0
                   np.exp(z) / (1 + np.exp(z)))  # For z < 0
```

**Lesson:** Always consider numerical stability when implementing mathematical functions.

---

### Challenge 3: Memory-Efficient Confusion Matrix Calculation

**Problem:**

- Creating full prediction matrix for confusion matrix wastes memory
- For large datasets (19k+ samples), this is inefficient

**Solution:**

```python
# Instead of creating matrices, use vectorized boolean operations
TP = np.sum((y_true == 1) & (y_pred == 1))
TN = np.sum((y_true == 0) & (y_pred == 0))
FP = np.sum((y_true == 0) & (y_pred == 1))
FN = np.sum((y_true == 1) & (y_pred == 0))
```

**Lesson:** NumPy's boolean indexing is highly efficient for such operations.

---

### Challenge 4: Encoding Ordinal Features Without Pandas

**Problem:**

- Features like experience (`<1`, `1`, `2`, ..., `>20`) have natural order
- Must preserve this order in encoding
- Cannot use Pandas `OrdinalEncoder`

**Solution:**

```python
def ordinal_encode(col, order):
    mapping = {val: idx for idx, val in enumerate(order)}
    encoded = np.array([mapping.get(val, -1) for val in col])
    return encoded, mapping

# Usage
experience_order = ['<1', '1', '2', ..., '20', '>20']
encoded_exp, mapping = ordinal_encode(experience_col, experience_order)
```

**Lesson:** Dictionary comprehension + list comprehension is powerful for custom encoding.

---

### Challenge 5: Implementing ROC Curve Without sklearn

**Problem:**

- ROC curve requires sorting predictions and calculating TPR/FPR at each threshold
- sklearn's `roc_curve()` is not allowed

**Solution:**

```python
def calculate_roc_auc(y_true, y_pred_proba):
    sorted_indices = np.argsort(y_pred_proba)[::-1]
    y_true_sorted = y_true[sorted_indices]

    tpr_list, fpr_list = [0], [0]
    tp, fp = 0, 0
    n_pos, n_neg = np.sum(y_true == 1), np.sum(y_true == 0)

    for label in y_true_sorted:
        if label == 1:
            tp += 1
        else:
            fp += 1
        tpr_list.append(tp / n_pos)
        fpr_list.append(fp / n_neg)

    auc = np.trapz(tpr_list, fpr_list)  # Trapezoidal integration
    return np.array(fpr_list), np.array(tpr_list), auc
```

**Lesson:** Understanding the algorithm allows pure NumPy implementation.

---

### Challenge 6: Cross-Validation Memory Management

**Problem:**

- K-fold CV creates multiple copies of data
- Training 5 models sequentially can cause memory issues

**Solution:**

```python
# Don't store all fold models, just metrics
for fold_idx, (train_idx, val_idx) in enumerate(folds):
    model = ModelClass(**params)
    model.verbose = False  # Reduce memory overhead
    model.fit(X[train_idx], y[train_idx])

    # Extract metrics immediately, don't store model
    metrics = calculate_metrics(y[val_idx], model.predict(X[val_idx]))
    fold_results.append(metrics)

    # Optional: del model to free memory
    del model
```

**Lesson:** Process fold results incrementally rather than storing all models.

---

## Future Improvements

### 1. Advanced Models

- [ ] Implement **Naive Bayes** from scratch for comparison
- [ ] Add **Decision Tree** classifier using NumPy
- [ ] Implement **Random Forest** with bagging
- [ ] Try **Neural Network** (2-3 layers) using only NumPy

### 2. Feature Engineering

- [ ] Create interaction features (e.g., `experience × training_hours`)
- [ ] Polynomial features for numerical variables
- [ ] Text analysis on `city` codes using embeddings
- [ ] Time-based features from `last_new_job`

### 3. Model Improvements

- [ ] Implement **SMOTE** for handling class imbalance
- [ ] Add **early stopping** to prevent overfitting
- [ ] Try **stochastic gradient descent** for faster training
- [ ] Implement **learning rate scheduling**

### 4. Evaluation Enhancements

- [ ] Add **precision-recall curve** analysis
- [ ] Implement **stratified K-fold** for better CV
- [ ] Calculate **confidence intervals** for metrics
- [ ] Add **calibration plots** for probability predictions

### 5. Code Optimization

- [ ] Parallelize cross-validation using multiprocessing
- [ ] Optimize matrix operations with NumPy broadcasting
- [ ] Add caching for expensive computations
- [ ] Profile code and optimize bottlenecks

### 6. Deployment

- [ ] Create REST API using Flask
- [ ] Build Streamlit dashboard for predictions
- [ ] Export model to ONNX format
- [ ] Dockerize the application

### 7. Documentation

- [ ] Add more inline code comments
- [ ] Create video tutorial
- [ ] Write blog post explaining NumPy tricks
- [ ] Add unit tests for all functions

---

## Contributors

### Author

**Trần Kim Ngọc**

- Student ID: 23120062
- Program: Computer Science / Data Science
- University: Ho Chi Minh City University of Science

### Acknowledgments

- Course: CSC17104 - Programming for Data Science
- Instructor: Lê Nhựt Nam
- Dataset: Kaggle HR Analytics Competition

---

## Contact

For questions, suggestions, or collaboration:

- **Email:** 23120062@student.hcmus.edu.vn

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

### MIT License Summary

```
MIT License

Copyright (c) 2024 Trần Kim Ngọc

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

**Last Updated:** December 2024

# **Project Status:** Completed

# hr-analytics-numpy

> > > > > > > 113d833dda85d92dc708f8fda8ba06125e47221f
