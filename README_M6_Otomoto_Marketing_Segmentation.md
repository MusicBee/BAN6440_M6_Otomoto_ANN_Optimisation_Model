# Otomoto Marketing Segmentation --- ANN Optimization with MLflow

## Project Overview

This project builds and evaluates Artificial Neural Network (ANN) models
for predicting customer marketing segments using the supplied
`m6_otomoto_marketing_segmentation.csv` dataset. The workflow recreates
a baseline ANN, compares alternative optimization configurations, tracks
each experiment with MLflow, evaluates the selected model, and attempts
to register the winning model in the MLflow Model Registry.

**Problem type:** Supervised, three-class classification.

**Target column:** `segment` (classes `0`, `1`, and `2`).

> Important: This workflow predicts the pre-existing `segment` labels in
> the dataset. It is not an unsupervised clustering workflow. The
> numeric labels do not have an inherent business meaning until the
> segment profiles are examined.

## Dataset

The notebook's dataset inspection describes the supplied data as:

-   **Rows:** 3,000
-   **Columns:** 14
-   **Target:** `segment`
-   **Target classes:** 0, 1, and 2
-   **Missing values:** None reported
-   **Duplicate rows:** None reported
-   **Identifier:** `customer_id`, excluded from model features
-   **Categorical predictor:** `region`
-   **Other predictors:** Numeric

The dataset is loaded from `m6_otomoto_marketing_segmentation.csv`.
Place the CSV in the notebook's working directory or update `DATA_PATH`
to its full path. Confirm that the inspected file is the intended
assignment dataset before running the notebook.

## Business Objective

The objective is to build a model that can classify customers into the
three existing marketing segments. A reliable classification model can
help marketing teams understand and prioritize customer groups, tailor
campaign messages, and support more informed resource allocation.

The business interpretation of each segment must be based on analysis of
the actual segment profiles. Useful profile comparisons may include
customer income, engagement, purchase amount, and recency where those
fields are present in the dataset. Do not assign business meanings to
segment IDs 0, 1, and 2 without supporting evidence.

## Methodology

### 1. Data inspection and preparation

The notebook performs the following steps:

-   Loads and inspects the CSV, including dimensions, data types,
    missing values, and target distribution.
-   Confirms that `segment` exists and contains at least two classes.
-   Checks for duplicate rows.
-   Excludes `customer_id` because it is an identifier rather than a
    predictive feature.
-   Separates numeric and categorical predictors.
-   Encodes the target labels using `LabelEncoder`.
-   Standardizes numeric features using `StandardScaler`.
-   One-hot encodes categorical features using
    `OneHotEncoder(handle_unknown="ignore")`.

### 2. Train, validation, and test split

The data is split using stratified sampling:

  Dataset partition     Proportion
  ------------------- ------------
  Training                     70%
  Validation                   15%
  Test                         15%

The random seed is `42`. Stratification preserves the relative class
distribution across the partitions. The preprocessing pipeline is fitted
on the training data only, then applied to validation and test data to
reduce data leakage.

### 3. ANN architecture

The baseline feed-forward ANN uses:

-   Input layer sized to the transformed feature set.
-   Hidden layer 1: 32 neurons, ReLU activation.
-   Hidden layer 2: 16 neurons, ReLU activation.
-   Output layer: 3 neurons, softmax activation.
-   Loss function: sparse categorical cross-entropy.
-   Batch size: 32.
-   Early stopping based on validation loss, with patience of 12 epochs
    and restoration of the best weights.
-   Learning-rate reduction on plateau, with factor 0.5, patience 5, and
    minimum learning rate `0.000001`.

The model is designed for multi-class classification rather than binary
churn prediction.

## Optimization Experiments

Four configurations are defined in the notebook:

  -----------------------------------------------------------------------------------------------------
  Run                           Optimizer /        Learning   Momentum    Dropout         L2    Maximum
                                configuration          rate                         strength     epochs
  ----------------------------- ---------------- ---------- ---------- ---------- ---------- ----------
  `01_Baseline_Adam`            Adam baseline         0.001        0.0       0.00     0.0000        100

  `02_Optimized_RMSprop`        RMSprop               0.001        0.0       0.00     0.0000        100

  `03_Optimized_SGD_Momentum`   SGD with               0.01        0.9       0.00     0.0000        100
                                momentum and                                                 
                                Nesterov                                                     

  `04_Tuned_Adam_Regularized`   Adam with            0.0005        0.0       0.20     0.0001        120
                                dropout and L2                                               
                                regularization                                               
  -----------------------------------------------------------------------------------------------------

The same train, validation, and test partitions are used for all
configurations. The tuned Adam configuration introduces dropout, L2
regularization, and a smaller learning rate. As a result, its comparison
with the baseline reflects a combined configuration change rather than
an optimizer-only change.

## Evaluation Metrics and Model Selection

The notebook calculates the following test metrics:

-   Accuracy
-   Macro precision
-   Macro recall
-   Macro F1-score
-   Weighted precision
-   Weighted recall
-   Weighted F1-score
-   Test loss
-   Epochs completed
-   Best validation loss

**Primary model-selection criterion:** Macro F1-score.

**Tie-breaker:** Accuracy.

Macro F1 is used as the primary criterion so that each of the three
customer segments contributes equally to the model-selection score.
Weighted metrics are also reported to reflect the class distribution.

The notebook generates a classification report and confusion matrix for
the selected model. These outputs should be reviewed to understand
performance for each segment.

No final metric values or winning run are stated in this README because
the notebook's experiment outputs are generated when the training cells
are executed. Populate the final assignment findings from the actual
`results_df` and MLflow run results after execution; do not substitute
results from a different Otomoto assignment or dataset.

## MLflow Experiment Tracking

MLflow records each model configuration as a separate run, including
parameters, metrics, tags, and training-history artifacts.

  Setting                Value
  ---------------------- ---------------------------------------------------
  Experiment name        `Otomoto_ANN_Marketing_Segmentation_Optimization`
  Model registry name    `Otomoto_Marketing_Segmentation_ANN`
  Tracking backend       Local file-based MLflow store
  Tracking URI pattern   `file:<project-working-directory>/mlruns`
  UI port                `5000`
  UI address             `http://127.0.0.1:5000`

The notebook sets the tracking URI to a local `mlruns` directory under
the current working directory. This differs from a SQLite tracking URI:
use the URI printed by the executed notebook when starting the UI.

### Launch the MLflow UI

From a terminal in the project working directory, run:

``` bash
mlflow ui --backend-store-uri ./mlruns --port 5000
```

Then open:

``` text
http://127.0.0.1:5000
```

Select the experiment:

``` text
Otomoto_ANN_Marketing_Segmentation_Optimization
```

Keep the terminal process running while using the UI. If the notebook is
run from a different working directory, adjust the `mlruns` path to
match the tracking URI printed by the notebook.

### Model registration

The notebook selects the best run using macro F1-score, with accuracy as
a tie-breaker. It logs the fitted preprocessing pipeline and model
metadata to the winning run, then attempts to register the Keras model
under:

``` text
Otomoto_Marketing_Segmentation_ANN
```

The notebook includes a registry verification step. Confirm that a model
version appears in the MLflow UI before reporting that registration
succeeded.

## Installation and Execution

The notebook installs these dependencies:

``` bash
pip install "mlflow>=2.12" tensorflow scikit-learn pandas numpy matplotlib joblib
```

Run the notebook from top to bottom after placing the dataset in the
expected location.

1.  Install the required Python packages.
2.  Place `m6_otomoto_marketing_segmentation.csv` in the notebook
    working directory, or update `DATA_PATH`.
3.  Execute the data inspection and preprocessing cells.
4.  Execute the stratified data split and feature transformation.
5.  Train all four ANN configurations.
6.  Review the generated `results_df` comparison.
7.  Verify the MLflow experiment runs and metrics.
8.  Register and verify the selected model.
9.  Review the classification report and confusion matrix.
10. Launch the MLflow UI to inspect runs, parameters, metrics, and
    artifacts.

## Suggested Project Structure

Adapt this structure to the actual files created by the notebook:

``` text
Otomoto-Marketing-Segmentation/
├── m6_otomoto_marketing_segmentation.csv
├── Otomoto_ANN_MLflow_Optimization.ipynb
├── mlruns/
├── outputs/
│   ├── figures/
│   └── reports/
├── models/
├── requirements.txt
└── README.md
```

The notebook stores MLflow runs and artifacts under the configured
tracking directory. Keep the dataset, model artifacts, and any
customer-level information private; do not commit sensitive data or
credentials to a public repository.

## Limitations and Governance

-   The target labels are pre-existing segment assignments. The model
    predicts those labels and does not independently discover customer
    groups.
-   The business meaning of each segment must be established by
    profiling the customers assigned to it.
-   Confirm that no predictor leaks information used to create the
    target segment.
-   Confirm that all predictors would be available at the time a real
    campaign decision is made.
-   Overall accuracy can conceal weak performance for an individual
    segment; inspect per-class precision, recall, F1-score, and the
    confusion matrix.
-   Results are dependent on the selected split and random seed.
    Repeated runs or additional validation would provide stronger
    evidence of stability.
-   The model should be evaluated on newer customer data before being
    used for live campaign decisions.
-   Fairness, privacy, and the operational consequences of segment-based
    targeting should be assessed before deployment.

## Recommended Next Steps

1.  Profile each segment using the available customer and marketing
    variables.
2.  Review the confusion matrix and class-level metrics for the selected
    ANN.
3.  Repeat experiments with multiple random seeds to assess result
    stability.
4.  Compare the ANN with suitable baseline models, such as multinomial
    logistic regression and tree-based classifiers.
5.  Check for target leakage and confirm feature availability at
    campaign decision time.
6.  Evaluate whether segment-based campaigns improve engagement,
    conversion, retention, or revenue.
7.  Review fairness and privacy implications.
8.  Monitor input data quality, segment distributions, and model
    performance after deployment.

## Conclusion

This assignment implements a reproducible supervised ANN workflow for
classifying the three existing Otomoto marketing segments. It compares
baseline Adam, RMSprop, SGD with momentum, and a tuned regularized Adam
configuration under a common data split. MLflow is used to track the
runs, compare metrics, and support registration of the selected model.
The final winning configuration and performance findings must be taken
from the executed notebook and MLflow results. Business recommendations
should be based on segment profiling and evidence from campaign
outcomes.

## References

-   TensorFlow. (n.d.). *TensorFlow documentation*.
    https://www.tensorflow.org/
-   MLflow. (n.d.). *MLflow documentation*.
    https://mlflow.org/docs/latest/index.html
-   scikit-learn developers. (n.d.). *scikit-learn documentation*.
    https://scikit-learn.org/stable/
