# Random survival forests and a clinical decision support system for cardiology e-consultation

Code, synthetic data, result tables and figures of the article:

> Morales J, Cordero A, Martínez-Mayoral A, Segura JV, Cinza-Sanjurjo S, Bertomeu-Gonzalez V, Otero-Garcia O, Rey-Aldana D, Arrarte V, Mazón P, González-Juanatey JR. *Random survival forest models to stratify mortality and cardiovascular hospitalization risk in patients referred to cardiology through e-consultation: the engine of a clinical decision support system.* International Journal of Medical Informatics (under review).

The study included 68,478 patients referred to cardiology by e-consultation in the Health Area of Santiago de Compostela (Spain) between 2009 and 2022. Two one-year outcomes, counted from the cardiology appointment, are modelled with random survival forests (scikit-survival):

- **All-cause mortality** (`Exitus`): death within one year.
- **Cardiovascular hospitalization** (`Readmission`): first cardiovascular hospital admission within one year (death before admission is censored; its role as a competing event is assessed in section 4.4 of the modelling notebook).

Candidate predictors: age, sex, heart failure, atrial fibrillation, hypertension, coronary heart disease, cerebrovascular disease, peripheral arterial disease, valvulopathy, cancer and e-consultation delay (> 7 days). The final models use 7 (mortality) and 9 (hospitalization) of them.

## Contents

| Path | Content |
|---|---|
| `notebooks/00_preprocessing.ipynb` | Preprocessing of the original database: definitions of the outcomes, follow-up times and censoring, exclusions, recoding. **Not runnable** (needs the original database); released without outputs as documentation. |
| `notebooks/01_rsf_modelling.ipynb` | Modelling and evaluation: descriptive analysis, hyperparameter tuning, permutation importance, forward selection, final models, evaluation on the test sample (discrimination, calibration, Brier score, classification, risk groups, SHAP, competing risks) and temporal validation. Runs on the synthetic data. |
| `cdss/CDSS_to_schedule_e_consultation.ipynb` | Prototype of the clinical decision support system, for Google Colab: predicted one-year risks for a new patient with each scheduling scenario (delay ≤ 7 or > 7 days). |
| `cdss/cdss_reference.joblib` | Cohort summaries used by the CDSS (age mean and SD, distribution and terciles of the training risk score, cohort mean risk, patient counts by profile for the count of similar patients). No outcomes, dates or identifiers. |
| `cdss/make_cdss_reference.py` | Builds `cdss_reference.joblib` from the study data and the final models. |
| `data/synthetic_data.csv` | Synthetic data (2,000 patients) with the same columns and coding as the study data. |
| `data/data_dictionary.csv` | Description of every column. |
| `data/make_synthetic_data.py` | Generator of the synthetic data. |
| `results/` | Result tables of the study data (aggregated, no individual records): grid search, permutation importance, forward selection, time-dependent AUC on the test sample and in the temporal validation. |
| `figures/` | Figures 1–6 of the article. |

The final models fitted on the study data (`rsf_final_exitus_compressed.joblib`, `rsf_final_readmission_compressed.joblib`) are published as assets of the release `models-v1` of the GitHub repository: https://github.com/iaProCardio/RSF_econsultancy/releases/tag/models-v1. The CDSS notebook downloads them automatically.

## Data availability

The study data contain clinical records and are not publicly available. They can be requested from the authors, subject to approval by the ethics committee (reference 2021/496) and the data controller.

To show the format of the data and to allow the code to be run, `data/synthetic_data.csv` contains **synthetic** patients: no real record is included. Each value is drawn at random from simple parametric models (age distribution, logistic models for the binary predictors, Weibull models for the times to death and to cardiovascular admission) whose parameters are rounded aggregated summaries of the real cohort (see `data/make_synthetic_data.py`). Events are about three times more frequent than in the real cohort, so that a small sample has enough events. **Results obtained with the synthetic data do not reproduce those of the article.**

## Running the code

### Modelling notebook

The environment file `requirements.txt` lists the versions of all the libraries used (Python 3.11):

```bash
python -m venv .venv && source .venv/bin/activate      # or a conda environment with Python 3.11
pip install -r requirements.txt
jupyter lab notebooks/01_rsf_modelling.ipynb
```

The notebook finds `data/` whether it is opened from `notebooks/` or from the repository root; to use other data, set `DATA_FILE` in its parameters cell. All the parameters are in one cell: data file, seeds, cross-validation folds, hyperparameter grid, selection margin, evaluation horizons, bootstrap resamples and temporal validation periods. Result tables, final models and figures are written to `outputs/` in the repository root. With the synthetic data the whole notebook runs in about 10 minutes on a laptop; with the study data the grid search, forward selection, bootstrap of the AUC and SHAP values take several hours.

Seeds are fixed for the train/test split (`SEED_SPLIT` = 42), the cross-validation folds and the forests (`RSF_SEED` = 20) and the folds of the permutation importance (`IMPORTANCE_SEED` = 21), so the results are reproducible with the same data and package versions.

### CDSS

Open `cdss/CDSS_to_schedule_e_consultation.ipynb` in Google Colab (File > Upload notebook, or open it from GitHub). The first cell installs the package versions with which the final models were saved; restart the session after it runs for the first time. Enter the profile of the patient in the form and run the cells. The notebook does not load any patient data: only the final models and `cdss_reference.joblib` (cohort summaries).

## License

- Code (notebooks and scripts): MIT License (`LICENSE`).
- Figures, result tables and synthetic data: Creative Commons Attribution 4.0 International (`LICENSE-CC-BY-4.0.md`).

## Citation

Please cite the article and this software (`CITATION.cff`). Zenodo DOI: [to be added].
