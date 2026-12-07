"""Precomputes the cohort summaries used by the CDSS notebook, so that the notebook loads only the
final models and this small file (cdss_reference.joblib), and never the patient data.

Run once from the cdss/ folder (or the project root), with processed_data.csv (output of notebooks/00_preprocessing.ipynb, not public) and
rsf_final_*.joblib in the project root:  python make_cdss_reference.py

The file contains only aggregated values (no individual records):
- age_mean, age_sd: mean and SD of age in the whole cohort, used to standardise age exactly as in
  build_matrices (01_rsf_modelling.ipynb).
- for each outcome:
  - score_values, score_cumprop: distinct risk scores of the training patients (rounded to 8 decimals,
    as in risk_groups of 01_rsf_modelling.ipynb) and the proportion of training patients with a score <= each of them,
    to compute the percentile of a new patient exactly;
  - tercile_cuts: terciles of the training risk score (risk groups Low / Intermediate / High);
  - cohort_mean_risk: mean predicted risk (%) at 30, 90, 180 and 365 days over the whole cohort,
    each patient with their own delay;
  - counts: number of patients of the cohort by value of the binary predictors of the model, Delay
    and age in years, for the count of similar patients.
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = '..' if os.path.exists(os.path.join('..', 'processed_data.csv')) else '.'
OUT = os.path.join(ROOT, 'cdss', 'cdss_reference.joblib')
HORIZONS = [30, 90, 180, 365]
SEED_SPLIT = 42
PREDICTORS = ['Age', 'Sex', 'AF', 'HT', 'PAD', 'Delay', 'Cancer', 'Valvulopathy', 'CVD', 'CHD', 'HF']

dat = pd.read_csv(os.path.join(ROOT, 'processed_data.csv'), sep=';', encoding='utf-8-sig')

# Age standardisation as in build_matrices (01): whole-cohort mean and SD
age_mean, age_sd = dat['Age'].mean(), dat['Age'].std()
X_std = dat[PREDICTORS].astype(float)
X_std['Age'] = (X_std['Age'] - age_mean) / age_sd

# Training sample of the models: same 80/20 split, stratified by hospital, as in 01_rsf_modelling.ipynb
X_train, _ = train_test_split(X_std, test_size=0.2, random_state=SEED_SPLIT, stratify=dat['Hospital'])

reference = {'age_mean': age_mean, 'age_sd': age_sd, 'n_cohort': len(dat), 'horizons': HORIZONS}
for o in ['Exitus', 'Readmission']:
    m = joblib.load(os.path.join(ROOT, f'rsf_final_{o.lower()}.joblib'))
    v = m['vars']

    # Risk score of the training patients, predicted once per distinct profile
    prof = X_train[v].value_counts().reset_index(name='n')
    prof['score'] = np.round(m['model'].predict(prof[v]), 8)
    dist = prof.groupby('score')['n'].sum().sort_index()
    scores = np.repeat(dist.index.to_numpy(), dist.to_numpy())

    # Mean predicted risk of the whole cohort, each patient with their own delay
    prof_all = X_std[v].value_counts().reset_index(name='n')
    surv = np.vstack([fn(HORIZONS) for fn in m['model'].predict_survival_function(prof_all[v])])
    cohort_risk = pd.Series(100 * np.average(1 - surv, axis=0, weights=prof_all['n']), index=HORIZONS)

    # Aggregated counts by binary predictors of the model, Delay and age in years
    keys = [c for c in v if c not in ('Age', 'Delay')] + ['Delay', 'Age']
    counts = dat.groupby(keys).size().rename('n').reset_index()

    reference[o] = {'vars': v,
                    'score_values': dist.index.to_numpy(),
                    'score_cumprop': dist.cumsum().to_numpy() / dist.sum(),
                    'tercile_cuts': np.quantile(scores, [1 / 3, 2 / 3]),
                    'cohort_mean_risk': cohort_risk,
                    'counts': counts}
    print(f"{o}: {len(dist)} distinct training scores, {len(counts)} count cells, "
          f"cohort mean risk at 365 d {cohort_risk[365]:.2f}%")

joblib.dump(reference, OUT)
print(f"Saved {OUT} ({os.path.getsize(OUT) / 1024:.0f} KB); age mean {age_mean:.4f}, SD {age_sd:.4f}")
