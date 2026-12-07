"""Generates synthetic_data.csv: a synthetic data set with the same columns, coding and format as the
processed data used in the study (68,478 patients, not publicly available).

No real patient record is used or copied. Every value is drawn at random from simple parametric models
whose parameters (hard-coded below) are aggregated summaries of the real cohort, rounded:
- Age: interpolated from 40 quantiles of the real age distribution (extremes trimmed to 15-98 years).
- Sex and the binary predictors: logistic models on age (linear and quadratic) and sex. The intercept of
  Valvulopathy (1% in the real cohort) is raised to about 3%, so that a small sample has some cases.
- Delay_days: 0-7 days if Delay = 0, otherwise drawn from 20 quantiles of the real distribution (capped at 200).
- Hospital and Year: marginal proportions; Full_year = 0 for about 5% of the appointments of 2022.
- Outcomes: Weibull accelerated failure time models of the time to death and to the first cardiovascular
  admission on the 11 predictors. The intercepts are lowered (EVENT_SHIFT) so that events are about three
  times more frequent than in the real cohort, so that the notebook can be run on a small sample.

The synthetic data reproduce the format and the main associations of the real data, but NOT its results:
the models fitted on them do not reproduce the figures of the paper.

Usage: python make_synthetic_data.py [n_patients] (default 2000; output synthetic_data.csv)
"""
import sys

import numpy as np
import pandas as pd

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
SEED = 2026
TAU = 365
EVENT_SHIFT = {'Exitus': 1.3, 'Readmission': 1.2}   # decrease of the AFT intercept (more events)

AGE_QUANTILES = [15, 20, 26, 32, 36, 40, 43, 46, 49, 51, 53, 55, 57, 59, 61, 62, 63, 65, 66, 67, 68, 69,
                 71, 72, 73, 74, 75, 76, 76, 77, 78, 79, 80, 81, 82, 83, 84, 86, 87, 89, 98]
# Logistic models: intercept, age, age^2 (age as (years - 65) / 18) and, for the predictors, sex
LOGIT = {'Sex': [-0.10, 0.24, 0.08],
         'HT': [-0.29, 0.75, -0.43, 0.12], 'AF': [-1.22, 1.01, -0.30, -0.14],
         'CHD': [-1.50, 0.52, -0.44, -0.78], 'HF': [-2.63, 1.45, -0.15, -0.21],
         'Valvulopathy': [-3.60, 1.24, -0.28, -0.25], 'PAD': [-2.82, 0.68, -0.31, -0.95],
         'CVD': [-3.27, 0.89, -0.23, -0.29], 'Cancer': [-1.73, 0.65, -0.52, -0.56],
         'Delay': [-0.57, -0.10, -0.02, 0.03]}
DELAY1_QUANTILES = [8, 8, 9, 10, 11, 12, 13, 14, 15, 17, 19, 21, 23, 27, 32, 39, 49, 70, 95, 117, 200]
HOSPITAL = {'H1': 0.877, 'H2': 0.084, 'H3': 0.039}
YEAR = {2009: 0.003, 2010: 0.085, 2011: 0.088, 2012: 0.089, 2013: 0.013, 2014: 0.054, 2015: 0.066,
        2016: 0.064, 2017: 0.068, 2018: 0.087, 2019: 0.092, 2020: 0.080, 2021: 0.108, 2022: 0.107}
# Weibull AFT models: log(T) = intercept + sum(coef * x) + W / rho (age as (years - 65) / 18)
AFT = {'Exitus': dict(rho=0.918, coef={'Intercept': 10.32, 'Age': -1.80, 'Sex': 0.55, 'AF': 0.21, 'HT': 0.24,
                                       'PAD': -0.33, 'Delay': 0.31, 'Cancer': -0.44, 'Valvulopathy': -0.45,
                                       'CVD': -0.15, 'CHD': -0.09, 'HF': -0.93}),
       'Readmission': dict(rho=0.676, coef={'Intercept': 9.83, 'Age': -0.51, 'Sex': 0.60, 'AF': -0.37, 'HT': 0.00,
                                            'PAD': -0.62, 'Delay': 0.31, 'Cancer': 0.18, 'Valvulopathy': -0.44,
                                            'CVD': -0.23, 'CHD': -0.88, 'HF': -1.34})}
COLUMNS = ['Exitus', 'Time_exitus', 'Readmission', 'Time_readm', 'Age', 'Sex', 'AF', 'HT', 'PAD', 'Delay',
           'Cancer', 'Valvulopathy', 'CVD', 'CHD', 'HF', 'Delay_days', 'Hospital', 'Year', 'Full_year']

rng = np.random.default_rng(SEED)
expit = lambda z: 1 / (1 + np.exp(-z))

d = pd.DataFrame(index=range(N))
d['Age'] = np.round(np.interp(rng.uniform(size=N), np.linspace(0, 1, len(AGE_QUANTILES)), AGE_QUANTILES))
a = (d['Age'] - 65) / 18
b = LOGIT['Sex']
d['Sex'] = rng.binomial(1, expit(b[0] + b[1] * a + b[2] * a ** 2))
for v, b in LOGIT.items():
    if v != 'Sex':
        d[v] = rng.binomial(1, expit(b[0] + b[1] * a + b[2] * a ** 2 + b[3] * d['Sex']))
d['Delay_days'] = np.where(d['Delay'] == 1,
                           np.round(np.interp(rng.uniform(size=N), np.linspace(0, 1, len(DELAY1_QUANTILES)),
                                              DELAY1_QUANTILES)),
                           rng.integers(0, 8, N)).astype(float)
d['Hospital'] = rng.choice(list(HOSPITAL), N, p=np.array(list(HOSPITAL.values())) / sum(HOSPITAL.values()))
d['Year'] = rng.choice(list(YEAR), N, p=np.array(list(YEAR.values())) / sum(YEAR.values()))
d['Full_year'] = np.where((d['Year'] == 2022) & (rng.uniform(size=N) < 0.05), 0, 1)

# End of follow-up: day 365, or earlier (1-364 days) if the first year is not completely observed
end_fu = np.where(d['Full_year'] == 1, TAU, rng.integers(1, TAU, N)).astype(float)

latent = {}
for o, m in AFT.items():
    lp = m['coef']['Intercept'] - EVENT_SHIFT[o] + sum(c * (a if v == 'Age' else d[v])
                                                       for v, c in m['coef'].items() if v != 'Intercept')
    latent[o] = np.floor(np.exp(lp) * rng.weibull(m['rho'], N))   # days (0 = same day)

death, adm = latent['Exitus'], latent['Readmission']
d['Exitus'] = ((death < TAU) & (death <= end_fu)).astype(int)
d['Time_exitus'] = np.minimum(death, end_fu)
# Readmission: first cardiovascular admission; censored at death, day 365 or end of follow-up
d['Readmission'] = ((adm <= TAU) & (adm <= end_fu) & (adm <= death)).astype(int)
d['Time_readm'] = np.minimum.reduce([adm, death, end_fu]).astype(float)

d = d[COLUMNS]
d.to_csv('synthetic_data.csv', sep=';', index=False, encoding='utf-8-sig')
print(f"synthetic_data.csv: {N} synthetic patients; Exitus {d['Exitus'].mean():.1%}, "
      f"Readmission {d['Readmission'].mean():.1%}")
