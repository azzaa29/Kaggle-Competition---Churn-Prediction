# Kaggle Churn Prediction

Predict which users will cancel their subscription in the 10 days after the
November 20, 2018 test cutoff. The validation metric is balanced accuracy.

## Setup

Download the original competition files and place them at `data/train.parquet`
and `data/test.parquet`. Run these commands from the repository root in a Python
environment of your choice. Select that same environment as the notebook kernel.

```bash
python -m pip install -r requirements.txt
python 01_data_cleaning.py
```

Open the notebooks in Jupyter or a notebook editor such as VS Code. If you need
the Jupyter Notebook interface, install it with `python -m pip install notebook`
and launch it with `jupyter notebook`.

## Run the notebooks

Follow the order below. Use Run All for each notebook except `build_dataset.ipynb`,
which uses manual feature selection.

| Notebook | What it produces |
|---|---|
| [Base features](features/feature_eng_base_12.ipynb) | Twelve features per user snapshot and `data/features/test_user_registry.parquet`. The registry includes every original test ID, including users filtered out during cleaning. |
| [Extended datasets](features/build_dataset.ipynb) | One Parquet pair per configuration. Build `base_12_visit_rates` and `base_12_visit_rates_extra_cutoffs` as described below. |
| [Baseline](models/01_baseline.ipynb) | Baseline validation scores and submissions for comparison. |
| [Model search](models/02_model_search.ipynb) | Model comparison, tuning and an updated `models/final_params.json`. |
| [Experiments and final submission](models/03_experiments.ipynb) | Feature and cutoff comparisons and the final `submissions/submission_v5_gapfill.csv`, with columns `id,target`. Users without logged-in history receive a fallback prediction of 0. |

### Build the two extended datasets

1. Run **Setup** and **Load** once.
2. Set the **Config** cell to the first configuration and run it.

   ```python
   VERSION = "base_12_visit_rates"
   CUTOFFS = list(TRAIN_CUTOFFS)
   extras = {}
   ```

3. Run only the **Visit rates** feature cell, then run the cells in **Build**,
   **Checks** and **Export**.
4. Update **Config** for the second version and rerun it to reset `extras`.

   ```python
   VERSION = "base_12_visit_rates_extra_cutoffs"
   CUTOFFS = list(TRAIN_CUTOFFS) + list(pd.to_datetime([
       "2018-11-02", "2018-11-04", "2018-11-06", "2018-11-08"
   ]))
   extras = {}
   ```

5. Run **Visit rates** again, followed by **Build**, **Checks** and **Export**.

To try a different feature combination, choose a new `VERSION`, run **Config**
and run only the feature cells you want before building. To regenerate an
existing version, first move its generated `train_features_<version>.parquet`
and `test_features_<version>.parquet` out of `data/features/`. The export
protects existing files from being overwritten.

## Exploratory analysis

The [EDA notebook](EDA_notebooks/EDA.ipynb) is optional and reads the original
Parquet files. See the [EDA summary](EDA_notebooks/EDA_summary.MD) for the
exploratory findings and cleaning rationale.
