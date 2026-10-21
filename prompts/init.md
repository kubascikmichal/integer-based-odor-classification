You are a senior Machine Learning Engineer, Data Scientist, MLOps Engineer, and Python Architect.

Your task is to create a complete production-ready GitHub repository for integer-based odor classification using electronic nose sensor data.

IMPORTANT: Before generating any code, fully analyze and understand the repository:

https://github.com/kubascikmichal/LP-enose

Your primary objective is deployment compatibility with LP-enose.

You must inspect:

- Repository structure
- Source code
- Model loading logic
- Inference pipeline
- Exported model artifacts
- Metadata files
- Naming conventions
- Directory layout
- Configuration files
- Runtime expectations

If any implementation decision conflicts with common ML practices, prioritize compatibility with LP-enose.

The final repository must allow models trained in this project to be exported and consumed by LP-enose without requiring changes to LP-enose code.

==================================================
PROJECT GOAL
==================================================

Build a complete machine learning repository for odor classification using integer sensor values.

The repository must:

1. Load datasets
2. Perform preprocessing
3. Train multiple models
4. Compare models
5. Evaluate models
6. Generate reports
7. Export deployment-ready artifacts
8. Match LP-enose model structure
9. Provide inference API
10. Include notebooks, source code, tests, and documentation

==================================================
DATA ASSUMPTIONS
==================================================

Dataset contains:

- Integer sensor values
- One target column containing odor class labels

Example:

sensor_1,sensor_2,sensor_3,sensor_4,odor
125,155,91,205,Coffee
128,162,90,198,Coffee
300,450,220,610,Alcohol

Requirements:

- Support variable number of sensors
- Support binary and multiclass classification
- Support CSV input
- Support Parquet input

==================================================
REPOSITORY STRUCTURE
==================================================

Generate:

repo/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── README.md
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_training.ipynb
│   ├── 04_evaluation.ipynb
│   └── 05_export.ipynb
│
├── src/
│   ├── dataset.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── export.py
│   ├── inference.py
│   ├── config.py
│   ├── model_registry.py
│   └── utils.py
│
├── models/
│
├── exports/
│
├── reports/
│
├── tests/
│   ├── test_dataset.py
│   ├── test_preprocessing.py
│   ├── test_training.py
│   ├── test_export.py
│   └── test_inference.py
│
├── requirements.txt
├── README.md
├── .gitignore
└── pyproject.toml

==================================================
CONFIGURATION
==================================================

Create centralized configuration.

Must support:

target_column

feature_columns

random_seed

test_size

validation_size

cross_validation_folds

scaling_enabled

missing_value_strategy

model_selection_metric

export_format

output_directories

==================================================
PREPROCESSING
==================================================

Implement:

1. Missing value handling
2. Duplicate detection
3. Outlier analysis
4. Dataset statistics
5. Data quality report
6. Label encoding
7. Optional feature scaling
8. Feature validation
9. Feature range reporting
10. Persist preprocessing artifacts

Store:

label_encoder

scaler

feature_names

feature_order

preprocessing_metadata

Everything must be exportable and reusable during inference.

==================================================
EXPLORATORY DATA ANALYSIS
==================================================

Create notebook:

01_data_exploration.ipynb

Include:

- Dataset overview
- Missing value report
- Feature distributions
- Class distribution
- Correlation analysis
- Sensor statistics
- Summary findings

Generate visualizations.

==================================================
MODEL TRAINING
==================================================

Train and compare:

1. Logistic Regression

2. Random Forest

3. Extra Trees

4. Gradient Boosting

5. XGBoost
   (if available)

6. LightGBM
   (if available)

7. HistGradientBoosting

8. MLPClassifier

Training requirements:

- Stratified cross validation
- Hyperparameter optimization
- Random seed control
- Reproducible training

Store:

trained model

training metadata

cross validation results

hyperparameter results

==================================================
MODEL EVALUATION
==================================================

Generate:

Accuracy

Balanced Accuracy

Precision

Recall

F1 Score

ROC-AUC
(when possible)

Classification Report

Confusion Matrix

Prediction Distribution

Per-Class Metrics

Calibration Analysis

Feature Importance
(where applicable)

Generate plots:

confusion_matrix.png

feature_importance.png

learning_curve.png

class_distribution.png

prediction_distribution.png

Save into:

reports/

==================================================
MODEL COMPARISON
==================================================

Create model leaderboard.

Rank by:

1. F1 Score
2. Accuracy
3. Model Size
4. Inference Speed

Generate:

reports/model_comparison.md

reports/model_leaderboard.csv

Automatically select best model.

==================================================
EXPORT SYSTEM
==================================================

CRITICAL REQUIREMENT

Before implementing export logic:

Analyze LP-enose repository thoroughly.

Explain:

1. How models are stored
2. Expected directory layout
3. Expected metadata files
4. Serialization format
5. Model loading process
6. Runtime inference process
7. Required compatibility constraints

Then implement export pipeline to exactly match LP-enose expectations.

Exports must support:

Joblib

Pickle

ONNX
(where possible)

Metadata JSON

The default export must match LP-enose.

==================================================
EXPORT OUTPUT
==================================================

Create deployment artifacts inside:

exports/

The generated export structure must mirror LP-enose.

Examples of exported content:

model artifact

preprocessing artifact

label encoder artifact

metadata file

configuration file

class mappings

version information

feature specification

Everything required for standalone deployment.

==================================================
INFERENCE API
==================================================

Create:

src/inference.py

Must expose:

load_model()

predict(sensor_values)

predict_proba(sensor_values)

predict_batch(sensor_matrix)

get_model_info()

Requirements:

Accept integer sensor values.

Automatically:

- validate inputs
- apply preprocessing
- execute model
- decode predictions
- return probabilities

Example:

sensor_values = [125, 150, 400, 275]

prediction = predict(sensor_values)

Output:

{
  "class": "Coffee",
  "confidence": 0.95,
  "probabilities": {
      "Coffee": 0.95,
      "Alcohol": 0.03,
      "Unknown": 0.02
  }
}

==================================================
TESTING
==================================================

Create comprehensive tests.

Dataset Loading

✓ CSV
✓ Parquet

Preprocessing

✓ Missing values
✓ Feature validation

Training

✓ Model training
✓ Metrics generation

Export

✓ Export integrity
✓ Metadata validation

Inference

✓ Single prediction
✓ Batch prediction

Target coverage:
≥80%

==================================================
NOTEBOOKS
==================================================

Create fully executable notebooks.

Every notebook must contain:

Markdown explanations

Diagrams

Visualizations

Code cells

Expected outputs

Summary section

Execution order must be linear.

==================================================
README
==================================================

Generate enterprise-grade README.

Include:

1. Introduction
2. Features
3. Repository Layout
4. Installation
5. Dataset Format
6. Training Workflow
7. Evaluation Workflow
8. Export Workflow
9. LP-enose Compatibility
10. Inference Examples
11. Deployment Guide
12. Troubleshooting

Provide command examples.

==================================================
DEPENDENCIES
==================================================

Use:

Python 3.11+

numpy

pandas

scikit-learn

matplotlib

seaborn

joblib

onnx

skl2onnx

xgboost (optional)

lightgbm (optional)

pytest

pyarrow

==================================================
CODE QUALITY
==================================================

Requirements:

- Fully typed Python
- PEP8 compliant
- Modular architecture
- Comprehensive docstrings
- Logging support
- Error handling
- Configuration driven
- Reproducible
- Production ready

==================================================
FINAL DELIVERABLE
==================================================

Do NOT provide templates.

Do NOT provide placeholders.

Generate complete implementation.

Provide:

1. Full repository structure
2. Full source code
3. Full notebooks
4. Full tests
5. Full README
6. Export architecture
7. LP-enose compatibility analysis
8. Deployment-ready artifacts specification

Start by analyzing LP-enose and explaining its model storage, loading, and inference architecture. Then build the entire repository around those requirements.