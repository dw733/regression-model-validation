# Regression model validation

One split made polynomial Ridge look better. It won just **7 of 15** comparisons when I changed the split. The interactive report shows the errors, which penalties were selected and why the simpler model held up.

[**Compare models**](https://dw733.github.io/applied-data-science-portfolio/regression.html) · [Download HTML](https://github.com/dw733/regression-model-validation/raw/refs/heads/main/explore.html)

![Regression model validation interactive preview](preview.png)

Run `python diagnostics.py` after rebuilding the experiment to check each fold against the recorded results and regenerate [diagnostic data](diagnostics.json). Residuals use the first repeat to avoid plotting each observation three times.

[![Project checks](https://github.com/dw733/regression-model-validation/actions/workflows/tests.yml/badge.svg)](https://github.com/dw733/regression-model-validation/actions/workflows/tests.yml)

My original regression experiment improved one held-out RMSE from 53.85 to 52.67 using polynomial features and Ridge. I wanted to check whether that modest gain survived different splits.

The new experiment uses the same outer folds for every model, with alpha tuning inside each training fold. It compares a mean-prediction baseline, linear regression, Ridge and polynomial Ridge.

**Open [experiment.html](experiment.html) locally** to filter the experiment ledger by repeat and model. The report works offline.

## What the new result says

Across three predefined seeds and five outer folds per seed, polynomial Ridge beats linear regression in **7 of 15 folds**. Mean pooled out-of-fold RMSE is **55.44** for polynomial Ridge and **55.06** for linear regression. The single-split improvement is not a stable overall advantage in this check. I would keep linear regression as the simpler benchmark default.

The ledger records each split hash, training/test count, chosen alpha, error and local fit time. The displayed 10th–90th percentile paired-gain range is descriptive variation, not a confidence interval.

## Reproduce the experiment

Use Python 3.12 in an activated virtual environment.

```bash
python -m pip install -r requirements.txt
python experiment.py
python -m unittest -v
```

The dataset is bundled with scikit-learn. No private data, API key or remote tracker is required.

[Recorded results](results/experiment.json) · [Code](experiment.py) · [Original notebook](Linear_Regression_Baseline_Improvements.ipynb)

## Data and evaluation boundaries

The [scikit-learn diabetes dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html) has 442 observations and ten baseline predictors. The target is a quantitative progression score. RMSE and MAE are in target-score units, not percentages. This is an educational benchmark.

Outer evaluation measures the tuned procedure. Inner three-fold validation chooses alpha. Scalers and polynomial transforms are fitted inside their pipelines. Each repeat produces one outer prediction per observation before pooled RMSE is calculated.

Repeats reuse the same 442 educational records, and their training sets overlap. This supplies a stability check, not a fresh external dataset or clinical validation. The original 89-record holdout remains a separately labelled historical result.

[Walkthrough](docs/INTERVIEW_GUIDE.md).

[Verification record](docs/VERIFICATION.md)

Mentor-guided project. AI assistance used for development and documentation.
