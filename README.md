# Titanic Survival Prediction — End-to-End Data Science

Predicting Titanic passenger survival end to end: data cleaning,
exploratory analysis, feature engineering, model comparison under a
shared cross-validation protocol, and a validated Kaggle submission
(public score **0.76076**). A second part of the repo collects six
smaller reproducible ML experiments (regression, clustering,
association rules, a from-scratch transformer, and more).

**Write-up:** [From Raw Data to a Kaggle Submission](https://medium.com/@fuweihao101/from-raw-data-to-a-kaggle-submission-cdc0f1e2e4b5)
**Video:** https://youtu.be/TO5L1EZtBiA

## Approach

1. Inspect the dataset and define the target (`Survived`).
2. Clean missing and inconsistent values.
3. Exploratory data analysis.
4. Engineer predictive features.
5. Train and compare models on identical folds.
6. Evaluate with cross-validation; check generalization on the Kaggle
   leaderboard.
7. Generate and validate the submission file.

Dataset: Kaggle *Titanic – Machine Learning from Disaster* — 891
training passengers with known outcomes, 418 test passengers.

## Key decisions

- **Age imputation:** missing ages were not replaced with one median.
  Each missing age was sampled from the observed training-age
  distribution conditional on sex and passenger class (age stage first,
  then an observed age from that stage), with fixed seeds for
  reproducibility. Replacing every missing age with 28 would have
  artificially inflated that age group.
- **Other missing values:** `Embarked` filled with the training mode,
  `Fare` with the training median, missing cabin represented by a
  `CabinKnown` indicator.
- **Engineered features:** `FamilySize`, `IsAlone`, `Title` (extracted
  from name), `CabinKnown`, `TicketGroupSize`, `FarePerPerson`,
  `AgeGroup`.

## Findings

Survival differed sharply by sex (female 74.20% vs male 18.89%),
passenger class (first 62.96% vs third 24.24%), and fare quartile
(highest 58.11% vs lowest 19.73%).

Four models compared with five-fold stratified cross-validation, same
folds and preprocessing for all:

| Model | Mean Accuracy | F1 Score | ROC-AUC |
|---|---:|---:|---:|
| Gradient Boosting | **0.8361** | **0.7768** | **0.8864** |
| Random Forest | 0.8350 | 0.7723 | 0.8786 |
| Decision Tree | 0.8316 | 0.7665 | 0.8607 |
| Logistic Regression | 0.8316 | 0.7744 | 0.8701 |

Gradient Boosting was selected (highest validation accuracy and
ROC-AUC). Out-of-fold predictions classified 745 of 891 training
passengers correctly. The Kaggle public score came in at **0.76076** —
below the 83.61% cross-validation accuracy, a concrete reminder that
validation performance overstates generalization to unseen data.

## Repository structure

```
part1/                  Titanic end-to-end project
  step4_eda.py
  step5_feature_engineering.py
  step6_model_training.py
  step7_generate_submission.py
  data/  images/  models/  results/
part2/                  six standalone ML experiments
  00_dynamic_todo_workspace/        operational analytics dashboard
  01_nyc_taxi_trip_prediction/      regression model comparison
  02_nano_llm_transformer/          character-level transformer from scratch
  customer_segmentation/            K-Means, five segments, silhouette 0.5547
  04_associative_pattern_mining/    frequent pairs and association rules
  05_data_science_skills_lab/       end-to-end classification
```

## How to run

```bash
pip install -r requirements.txt

# Titanic pipeline, from the repository root:
python part1/step4_eda.py
python part1/step5_feature_engineering.py
python part1/step6_model_training.py
python part1/step7_generate_submission.py
# submission written to part1/results/submission.csv

# Part 2 experiments, individually:
python part2/01_nyc_taxi_trip_prediction/run_experiment.py
```

## Limitations and next steps

- Distribution-based age imputation preserves age-group proportions
  but still introduces sampled values.
- Model comparison used a limited hyperparameter search; nested
  cross-validation or systematic tuning would make selection more
  robust.
- Cabin deck, family surnames, and shared-ticket relationships could
  be modeled further.

Built by Weihao Fu. Dataset: Kaggle, *Titanic – Machine Learning from
Disaster*.
