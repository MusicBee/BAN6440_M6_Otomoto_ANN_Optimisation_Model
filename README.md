# Otomoto ANN Marketing Segmentation Optimization

## Project Overview

This project evaluates Artificial Neural Network (ANN) configurations
for predicting customer churn at Otomoto. The goal is to help marketing
teams identify customers who may discontinue service, prioritize
retention activities, personalize offers, and allocate campaign
resources effectively.

Four configurations were compared: 1. Baseline Adam 2. Optimized RMSprop
3. Optimized SGD with Momentum 4. Tuned Adam Regularized

MLflow was used to track experiment runs and compare logged metrics and
other experiment information.

## Dataset and Target

-   Dataset: `teleconnect.csv`
-   Target: `Churn`
-   Target encoding: `1` = churn; `0` = non-churn

The documented preparation process excludes the customer identifier,
converts `TotalCharges` to numeric, imputes missing values, one-hot
encodes categorical variables, and standardizes numerical variables. The
reported split is stratified 70% training, 15% validation, and 15%
testing, with random seed `42`.

## ANN Methodology

The report describes a common ANN setup with two hidden layers of 32 and
16 neurons, ReLU hidden-layer activations, and a sigmoid output for
binary classification. The loss function is binary cross-entropy. The
documented training settings include batch size 32, maximum 100 epochs,
learning rate 0.001, and early stopping based on validation loss with
patience 10 and restoration of the best weights. A classification
threshold of 0.50 was used where applicable.

The four reported results compare complete configurations. Unless all
other settings are confirmed identical, differences should not be
attributed to optimizer choice alone.

## Experimental Results

Scores below are proportions, reproduced from the latest experiment
results.

  ------------------------------------------------------------------------
  Metric        Baseline Adam      Optimized   SGD Momentum     Tuned Adam
                                     RMSprop                   Regularized
  ------------ -------------- -------------- -------------- --------------
  Accuracy             0.7667         0.7689         0.7533     **0.7800**

  Macro                0.7625     **0.7716**         0.7488         0.7742
  precision                                                 

  Macro recall         0.7650         0.7635         0.7526     **0.7763**

  Macro                0.7634         0.7671         0.7501     **0.7751**
  F1-score                                                  

  Weighted             0.7639         0.7715         0.7493     **0.7785**
  precision                                                 

  Weighted             0.7667         0.7689         0.7533     **0.7800**
  recall                                                    

  Weighted             0.7649         0.7698         0.7506     **0.7792**
  F1-score                                                  

  Evaluation           0.5263         0.5339         0.5415     **0.5258**
  loss                                                      

  Epochs                   23             25             25             36
  completed                                                 

  Best             **0.4875**         0.5148         0.5106         0.5092
  validation                                                
  loss                                                      
  ------------------------------------------------------------------------

### Key Findings

-   Tuned Adam Regularized achieved the highest accuracy (0.7800), macro
    recall (0.7763), macro F1-score (0.7751), and weighted F1-score
    (0.7792).
-   RMSprop achieved the highest macro precision (0.7716) and weighted
    precision (0.7715).
-   Baseline Adam achieved the lowest best validation loss (0.4875).
-   SGD with Momentum recorded the lowest accuracy (0.7533) and macro
    F1-score (0.7501).

### Model Selection

Tuned Adam Regularized is the leading candidate based on the reported
aggregate classification metrics. RMSprop is a useful alternative where
precision is emphasized. Baseline Adam should remain the reference
configuration because it achieved the lowest best validation loss.

This recommendation is provisional. The configuration with the strongest
classification metrics did not have the lowest best validation loss.
Further checks of class-specific errors, repeated-run stability, and
business requirements are necessary before deployment.

## MLflow Tracking

-   Experiment: `Otomoto_ANN_Marketing_Segmentation_Optimization`
-   Experiment ID: `1`
-   Tracking URI:
    `sqlite:///C:/Users/Kayode Ogunyemi/PycharmProjects/WelcomeScreen/mlflow.db`
-   Local UI: `http://127.0.0.1:5000`

To launch the MLflow UI on the machine hosting the SQLite database, run:

``` bash
mlflow ui --backend-store-uri "sqlite:///C:/Users/Kayode Ogunyemi/PycharmProjects/WelcomeScreen/mlflow.db" --port 5000
```

Then open `http://127.0.0.1:5000` and select
`Otomoto_ANN_Marketing_Segmentation_Optimization`. Keep the terminal
running while using the UI. The URI is specific to the recorded Windows
environment and must be updated if the database is moved.

## Suggested Project Structure

Adapt this example to the actual project files and paths:

``` text
Otomoto-ANN-Optimization/
├── data/
│   └── teleconnect.csv
├── notebooks/
│   └── ann_optimization.ipynb
├── outputs/
│   ├── figures/
│   └── reports/
├── models/
├── mlruns/
├── mlflow.db
├── requirements.txt
└── README.md
```

The exact script names, dependency versions, and data paths were not
included in the supplied experiment summary. Do not commit
customer-level data, credentials, or sensitive artifacts to a public
repository.

## Reproducing the Work

1.  Set up the Python environment and install dependencies recorded by
    the project.
2.  Place `teleconnect.csv` in the data location expected by the
    training code.
3.  Confirm the preprocessing, data split, ANN architecture, and
    training settings.
4.  Run the training workflow for each of the four configurations.
5.  Confirm that each run logs its parameters, metrics, and relevant
    artifacts to the intended MLflow experiment.
6.  Compare the runs in the MLflow UI.
7.  Generate the evaluation summary and visualizations from the
    experiment results.

## Limitations

-   The supplied comparison contains one reported result per
    configuration; variability across random seeds is not shown.
-   Class-specific precision and recall, confusion matrices, ROC-AUC,
    and PR-AUC are not included in the latest results.
-   The suitability of the 0.50 classification threshold for campaign
    costs has not been established.
-   Aggregate metrics do not establish fairness across customer groups.
-   Predictive metrics do not demonstrate actual retention lift,
    campaign conversion, or incremental revenue.
-   Baseline Adam's lower best validation loss differs from the
    classification-metric ranking and warrants investigation.

## Recommended Next Steps

1.  Repeat each configuration across multiple random seeds and report
    mean performance and variability.
2.  Inspect training and validation learning curves.
3.  Produce confusion matrices and class-specific precision, recall, and
    F1-scores.
4.  Evaluate ROC-AUC and PR-AUC where appropriate.
5.  Tune the classification threshold using validation data and explicit
    business costs.
6.  Investigate class weighting or suitable resampling, applying
    resampling only to training data.
7.  Compare the ANN with baseline and tree-based classification models.
8.  Evaluate error rates across relevant customer groups.
9.  Run a controlled retention campaign and measure retention lift,
    conversion, cost per retained customer, and incremental revenue.
10. Establish post-deployment monitoring for data quality, prediction
    distributions, and model performance.

## Conclusion

Tuned Adam Regularized achieved the strongest reported aggregate
classification results, with 78.00% accuracy and a 77.51% macro
F1-score. RMSprop led on precision, while baseline Adam achieved the
lowest best validation loss. These results support taking Tuned Adam
Regularized forward for further evaluation while retaining the other
configurations as comparators. Additional validation and controlled
business testing are required before operational deployment.

## References

-   Keras. (n.d.). *Optimizers*. https://keras.io/optimizers/
-   Kingma, D. P., & Ba, J. (2015). *Adam: A method for stochastic
    optimization*. International Conference on Learning Representations.
    https://arxiv.org/abs/1412.6980
-   scikit-learn developers. (n.d.). *Metrics*.
    https://scikit-learn.org/stable/api/sklearn.metrics.html
