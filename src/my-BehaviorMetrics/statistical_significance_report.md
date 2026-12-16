# Nonparametric Statistical Significance Report (Kruskal-Wallis H-test)

Generated on: 2026-07-30 01:56:32
This report assesses whether the performance differences between the models are statistically significant.
The Kruskal-Wallis test does not assume a normal distribution of the datasets.

## Town / Map: Town02
---------------------

### 1. Lateral Deviation (Mean Absolute Error, non-collided runs)
Comparing lateral deviation distributions across models:
  * **ddpg**: 18 runs (mean: 0.0968m, std: 0.0205m)
  * **ppo**: 22 runs (mean: 0.0980m, std: 0.1361m)
  * **sac**: 24 runs (mean: 0.0735m, std: 0.0205m)
  * **td3**: 21 runs (mean: 0.1005m, std: 0.0191m)
  * **H-statistic:** 27.6096
  * **p-value:** p < 0.001 (Highly Significant ***)

### 2. Lane Invasions (All runs)
Comparing lane invasion distributions across models:
  * **ddpg**: 24 runs (mean: 1.500, std: 2.102)
  * **ppo**: 24 runs (mean: 1.833, std: 2.357)
  * **sac**: 24 runs (mean: 0.000, std: 0.000)
  * **td3**: 23 runs (mean: 1.000, std: 1.888)
  * **H-statistic:** 17.2815
  * **p-value:** p < 0.001 (Highly Significant ***)

==================================================

## Town / Map: Town06
---------------------

### 1. Lateral Deviation (Mean Absolute Error, non-collided runs)
Comparing lateral deviation distributions across models:
  * **ddpg**: 21 runs (mean: 0.0615m, std: 0.0153m)
  * **ppo**: 24 runs (mean: 0.0857m, std: 0.1689m)
  * **sac**: 24 runs (mean: 0.0584m, std: 0.0215m)
  * **td3**: 24 runs (mean: 0.0761m, std: 0.0219m)
  * **H-statistic:** 21.2590
  * **p-value:** p < 0.001 (Highly Significant ***)

### 2. Lane Invasions (All runs)
Comparing lane invasion distributions across models:
  * **ddpg**: 24 runs (mean: 1.667, std: 2.867)
  * **ppo**: 24 runs (mean: 0.583, std: 1.681)
  * **sac**: 24 runs (mean: 0.000, std: 0.000)
  * **td3**: 24 runs (mean: 0.708, std: 1.837)
  * **H-statistic:** 15.7222
  * **p-value:** p = 0.0013 (Significant **)

==================================================

## Town / Map: Town10HD
-----------------------

### 1. Lateral Deviation (Mean Absolute Error, non-collided runs)
Comparing lateral deviation distributions across models:
  * **ddpg**: 24 runs (mean: 0.0543m, std: 0.0093m)
  * **ppo**: 24 runs (mean: 0.0497m, std: 0.0123m)
  * **sac**: 24 runs (mean: 0.0548m, std: 0.0165m)
  * **td3**: 24 runs (mean: 0.0639m, std: 0.0154m)
  * **H-statistic:** 15.2811
  * **p-value:** p = 0.0016 (Significant **)

### 2. Lane Invasions (All runs)
Comparing lane invasion distributions across models:
  * **ddpg**: 24 runs (mean: 0.000, std: 0.000)
  * **ppo**: 24 runs (mean: 0.000, std: 0.000)
  * **sac**: 24 runs (mean: 0.000, std: 0.000)
  * **td3**: 24 runs (mean: 0.000, std: 0.000)
  * *Test Skipped:* All samples are identical (zero variance).

==================================================
