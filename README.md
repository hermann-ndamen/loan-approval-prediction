# Predicting Loan Approvals with Statistical and Machine Learning Techniques

A full statistical and machine-learning study that predicts whether a loan
application is **approved or denied**, from missing-data imputation and formal
hypothesis testing through to five tuned classifiers, compared not just on
accuracy but on how well they catch the minority class: the rejections.

> Research project, Middle East Technical University (Ankara). The full write-up
> is in [`report/loan-approval-report.pdf`](report/loan-approval-report.pdf).

---

## The problem

Lenders approve or deny a loan on a handful of applicant variables, and getting
that call wrong is costly in both directions. The hard part is not predicting
the approvals, which any model does well, it is catching the **rejections**. In
this dataset rejections are the minority class, so a model can post a high
overall accuracy while quietly missing most of the cases that actually matter.
The goal was to model approval honestly: understand what really drives the
decision, then compare models on minority-class recall, not just a headline
accuracy number.

---

## Pipeline

```mermaid
flowchart LR
    A["Data<br/><small>Kaggle Loan Prediction</small>"] --> B["Impute<br/><small>MICE · pmm · 12% missing</small>"]
    B --> C["EDA + tests<br/><small>chi-square · Wilcoxon</small>"]
    C --> D["Five models<br/><small>LR · SVM · RF · XGBoost · ANN</small>"]
    D --> E["Tune + rebalance<br/><small>grid-search CV · SMOTE</small>"]
    E --> F["Compare<br/><small>accuracy vs minority recall</small>"]
```

1. **Data.** The [Kaggle Loan Prediction Problem dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset).
   Target `Loan_Status` (Y/N); predictors include Gender, Married, Dependents,
   Education, Self_Employed, ApplicantIncome, CoapplicantIncome, LoanAmount,
   Loan_Amount_Term, Credit_History, and Property_Area.
2. **Imputation.** ~12% of values were missing, imputed with **MICE** (predictive
   mean matching). The imputation was validated by checking the kernel densities
   of the imputed vs. raw distributions, which matched closely.
3. **Exploratory analysis.** Five research questions on the drivers of approval
   (credit history, gender, total income, education, property area).
4. **Confirmatory analysis.** Each question turned into a formal test:
   **chi-square** for the categorical relationships and, where a mean comparison
   failed its normality check, the non-parametric **Wilcoxon rank-sum** test.
5. **Modelling.** Stratified train/test split, then five model families, each
   tuned with cross-validated grid search, and each run with balanced class
   weights and **SMOTE** variants to handle the class imbalance.
6. **Comparison.** Models judged on accuracy *and* per-class recall, with a focus
   on class 0 (rejections).

---

## What the statistics said

| Research question | Test | Result |
| --- | --- | --- |
| Does credit history affect approval? | Chi-square | **Significant** (p ≈ 2.2e-16) |
| Does gender affect approval? | Chi-square | Not significant (p ≈ 0.69) |
| Does total income differ by outcome? | Wilcoxon | Not significant (p ≈ 0.57) |
| Does education affect approval? | Chi-square | Not significant (p ≈ 0.06) |
| Does property area affect approval? | Chi-square | **Significant** (p ≈ 0.013) |

**Credit history** was by far the strongest signal, in both the hypothesis tests
and the model coefficients. Gender showed no significant association with
approval.

---

## Model results

| Model | Accuracy | Class 0 recall (rejections) | Notes |
| --- | --- | --- | --- |
| Logistic Regression (Lasso) | **81.4%** | low | best raw accuracy; credit history the top coefficient |
| Tuned Random Forest | 79.7% | low | strong accuracy after GridSearchCV tuning |
| Tuned XGBoost | 79.7% | low | best overall accuracy + class-1 performance |
| Basic SVM | 79.7% | 0.44 | class-1 recall ~0.99 |
| SMOTE + SVM | 69.9% | 0.49 | more balanced, at a cost to accuracy |
| **Balanced XGBoost** | lower | **0.53** | highest minority-class recall of all models |
| ANN | — | decent | least competitive; tuning did not help |

**The real finding is the trade-off.** If you optimise for raw accuracy you pick
Logistic Regression. If fairness to the minority class matters (catching
rejections), you pick **Balanced XGBoost**, which reached the highest class-0
recall at **53%**. There is no single best model; the right choice depends on
what a wrong rejection costs you.

---

## Methods & tools

| Piece | Choice |
| --- | --- |
| Imputation | MICE (predictive mean matching) |
| Hypothesis testing | Chi-square, Wilcoxon rank-sum |
| Models | Logistic Regression (+ Ridge/Lasso), SVM, Random Forest, XGBoost, ANN |
| Imbalance handling | balanced class weights, SMOTE |
| Tuning | cross-validated grid search |
| Languages | R (logistic regression, MICE) and Python (scikit-learn, XGBoost) |

---

## What I would do differently

- **SHAP values** for per-prediction explainability, instead of leaning on
  coefficients alone.
- **Stratified K-fold** so the class imbalance is handled inside every fold.
- **Subgroup fairness**: measure recall separately for gender, marital status,
  and property area, to check the model is not fair on average but unfair to a
  specific group.

---

## Repository contents

- [`report/loan-approval-report.pdf`](report/loan-approval-report.pdf) — the full
  research report (methodology, figures, tables, and results).

> This repository is the research write-up and report. The analysis was done in
> R (logistic regression and the MICE imputation) and Python (SVM, random
> forest, XGBoost, and the neural network); the notebooks can be added here.

---

## License

Report and write-up © Hermann Ndamen. Shared for portfolio and educational
purposes. See [`LICENSE`](LICENSE).
