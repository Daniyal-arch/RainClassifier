# Rain Prediction Model: Architecture

A supervised classification pipeline that predicts whether it rains on a given day at an
Australian weather station, from that day's weather observations and whether it rained the day
before. It compares a tuned Random Forest with a tuned Logistic Regression.

```
Python · pandas · scikit-learn (ColumnTransformer, Pipeline, GridSearchCV, StratifiedKFold) · seaborn
Data: weatherAUS (145,460 daily observations from many stations, 20 features)
```

---

## 1. Pipeline

```mermaid
flowchart LR
    CSV["weatherAUS CSV"] --> DROP["drop Sunshine, Evaporation<br/>(most values missing)"]
    DROP --> IMP["impute: median (numeric),<br/>most frequent (categorical)"]
    IMP --> REN["reframe target:<br/>RainToday → RainYesterday<br/>RainTomorrow → RainToday"]
    REN --> SEA["Date → Season<br/>(southern hemisphere)"]
    SEA --> SPLIT["stratified 80/20 split"]
    SPLIT --> PIPE

    subgraph PIPE["sklearn Pipeline"]
        direction TB
        CT["ColumnTransformer<br/>StandardScaler (numeric)<br/>OneHotEncoder, handle_unknown=ignore (categorical)"]
        CT --> CLF["classifier<br/>RandomForest or LogisticRegression"]
    end

    PIPE --> GS["GridSearchCV<br/>StratifiedKFold(5, shuffle)"]
    GS --> EVAL["test set: classification report,<br/>confusion matrix"]
```

### Steps

1. **Missing values**: `Sunshine` and `Evaporation` are dropped because most of their values
   are missing. Other numeric columns get the median, categorical columns the most frequent
   value (`src/utils.py` `handle_missing_values`).
2. **Target reframing**: the task is "will it rain today, given what we know so far", so
   `RainToday` becomes the feature `RainYesterday` and `RainTomorrow` becomes the target
   `RainToday`.
3. **Season feature**: the month becomes a season, with southern-hemisphere seasons
   (December to February is summer). The raw date is then dropped.
4. **Preprocessing inside the pipeline**: a `ColumnTransformer` scales numeric features and
   one-hot encodes categorical ones (`Location`, wind directions, `RainYesterday`, `Season`).
   `handle_unknown='ignore'` means a category not seen in training does not break prediction.
   Because the transformer is a pipeline step, it is fitted on the training folds only during
   cross-validation.
5. **Model selection**: `GridSearchCV` with stratified 5-fold cross-validation.
   - Random Forest: `n_estimators` ∈ {50, 100}, `max_depth` ∈ {None, 10, 20},
     `min_samples_split` ∈ {2, 5}.
   - Logistic Regression (`liblinear`): penalty ∈ {L1, L2}, `class_weight` ∈ {None, balanced}.
6. **Evaluation** on the held-out 20 %: precision, recall and F1 per class, and the confusion
   matrix.

### Result

| Model | CV accuracy | Test accuracy | Macro recall |
|---|---|---|---|
| Random Forest (best grid) | 0.85 | 0.86 | 0.72 |

About 22 % of days are rain days. Accuracy is therefore flattered by the majority class, and
the recall on rain days is the number to watch.

---

## 2. Design decisions

| Decision | Why |
|---|---|
| One `Pipeline` for preprocessing + model | no train/test skew; the same object predicts on new data; preprocessing is refit per CV fold |
| Stratified split and folds | keeps the ~22 % rain rate equal in every split |
| Random Forest + Logistic Regression | a non-linear model and an interpretable linear baseline |
| `class_weight='balanced'` in the grid | lets the search trade accuracy for recall on the minority class |

---

## 3. Known limitations and how to fix them

These matter for a model that would be used for real forecasts:

1. **Imputation before the split.** The imputers are fitted on the whole dataset before the
   train/test split, so test statistics leak into training. Fix: move `SimpleImputer` into the
   numeric and categorical branches of the `ColumnTransformer`.
2. **Random split of time-series data.** Days from the same week land in both train and test,
   and neighbouring days are correlated. Fix: a time-based split (train on earlier years, test
   on the latest year) or `TimeSeriesSplit`.
3. **Same-day observations.** Features such as `Humidity3pm` and `Cloud3pm` are measured on the
   day being predicted. They make the model strong at "did it rain today" but are not
   available for a morning forecast. Fix: use only 9 am and previous-day features for a true
   forecast, and report both settings.
4. **Accuracy as the search metric** on imbalanced classes. Fix: optimise F1, recall or
   average precision (PR-AUC), and tune the decision threshold.
5. **Tuning by mutation.** The second search reuses the first `GridSearchCV` object by
   changing `param_grid`. Fix: a fresh search object per model, or one search over a list of
   grids, so results cannot mix.
6. **Explainability**: add permutation importance for both models.
