# ChEMBL 37 temporal external benchmark

10 targets, 51,604 training molecules first reported through 2020, and 11,776 test molecules first reported in 2021–2025. Metrics are averaged over seeds 42, 43, and 44 within each target. The cross-target SD uses the sample standard deviation.

TimeOptW uses the frozen cohort and calibrates against the frozen 2020 historical labels. Each model fitted inside a TimeOptW fold uses only potency measurements through that fold’s last training year. The roster was curated through 2020, so historical molecules removed by the 2020 curation can be absent from early folds. Fold-level counts are recorded under `time_fit_labels` in `cross_target_stats.json`.

The direction metric counts all qualifying train–test cliff pairs under the audited MoleculeACE v2.0.1 definition and checks the predicted test direction relative to the observed train potency. A zero predicted direction counts as incorrect.

## Model leaderboard

| Model | Overall RMSE | Cliff RMSE | Prospective cliff RMSE | Non-cliff RMSE | MAE | R² | Spearman ρ | Cliff pair direction accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E_Multi_CatBoost_TimeOptW | 1.1136 ± 0.2268 | 1.1538 ± 0.2223 | 1.0198 ± 0.2025 | 1.0974 ± 0.2382 | 0.8778 ± 0.2041 | 0.0932 ± 0.3199 | 0.4090 ± 0.1504 | 0.9109 ± 0.0452 |
| E_Multi_CatBoost_GroupOptW | 1.1046 ± 0.2073 | 1.1447 ± 0.2039 | 1.0270 ± 0.2082 | 1.0906 ± 0.2222 | 0.8698 ± 0.1862 | 0.1124 ± 0.2653 | 0.4201 ± 0.1204 | 0.9085 ± 0.0461 |
| E_Multi_CatBoost_OptW | 1.1093 ± 0.2058 | 1.1491 ± 0.2033 | 1.0274 ± 0.2092 | 1.0957 ± 0.2214 | 0.8723 ± 0.1837 | 0.1052 ± 0.2603 | 0.4165 ± 0.1190 | 0.9083 ± 0.0461 |
| E_Multi_DirectMLP_OptW | 1.1210 ± 0.2033 | 1.1582 ± 0.1934 | 1.0349 ± 0.2164 | 1.1084 ± 0.2223 | 0.8792 ± 0.1780 | 0.0871 ± 0.2505 | 0.4077 ± 0.1210 | 0.9099 ± 0.0503 |
| E_Multi_DirectMLP_GroupOptW | 1.1208 ± 0.2029 | 1.1583 ± 0.1944 | 1.0350 ± 0.2150 | 1.1080 ± 0.2218 | 0.8795 ± 0.1778 | 0.0872 ± 0.2512 | 0.4075 ± 0.1212 | 0.9104 ± 0.0505 |
| K_Multi_SVR | 1.1172 ± 0.1956 | 1.1545 ± 0.1922 | 1.0360 ± 0.2122 | 1.1057 ± 0.2143 | 0.8758 ± 0.1709 | 0.0944 ± 0.2315 | 0.4166 ± 0.1095 | 0.9088 ± 0.0507 |
| E_Multi_FiLM_TimeOptW | 1.1154 ± 0.1973 | 1.1548 ± 0.1932 | 1.0386 ± 0.2153 | 1.1027 ± 0.2157 | 0.8744 ± 0.1718 | 0.0978 ± 0.2311 | 0.4181 ± 0.1082 | 0.9072 ± 0.0494 |
| E_Multi_DirectMLP_TimeOptW | 1.1247 ± 0.2035 | 1.1623 ± 0.1920 | 1.0404 ± 0.2228 | 1.1117 ± 0.2232 | 0.8807 ± 0.1743 | 0.0835 ± 0.2338 | 0.4105 ± 0.1130 | 0.9092 ± 0.0487 |
| E_Multi_FiLM_GroupOptW | 1.1219 ± 0.2038 | 1.1608 ± 0.1999 | 1.0411 ± 0.2119 | 1.1093 ± 0.2212 | 0.8804 ± 0.1809 | 0.0852 ± 0.2542 | 0.4096 ± 0.1190 | 0.9068 ± 0.0495 |
| B1_CatBoost | 1.1189 ± 0.2415 | 1.1607 ± 0.2419 | 1.0436 ± 0.1944 | 1.0995 ± 0.2458 | 0.8924 ± 0.2255 | 0.0771 ± 0.3852 | 0.3997 ± 0.1637 | 0.9067 ± 0.0449 |
| E_Multi_FiLM_OptW | 1.1279 ± 0.2092 | 1.1677 ± 0.2027 | 1.0462 ± 0.2153 | 1.1144 ± 0.2265 | 0.8857 ± 0.1863 | 0.0758 ± 0.2623 | 0.4050 ± 0.1232 | 0.9037 ± 0.0504 |
| E_Multi_FiLM_PriorN | 1.1303 ± 0.2107 | 1.1705 ± 0.2048 | 1.0471 ± 0.2134 | 1.1166 ± 0.2275 | 0.8875 ± 0.1883 | 0.0707 ± 0.2717 | 0.4017 ± 0.1265 | 0.9042 ± 0.0498 |
| K_RBF_SVM | 1.1115 ± 0.2232 | 1.1601 ± 0.2333 | 1.0477 ± 0.2126 | 1.0941 ± 0.2291 | 0.8767 ± 0.2089 | 0.0933 ± 0.3330 | 0.4131 ± 0.1474 | 0.9094 ± 0.0568 |
| E_Multi_FiLM | 1.1365 ± 0.2139 | 1.1768 ± 0.2071 | 1.0526 ± 0.2145 | 1.1225 ± 0.2305 | 0.8923 ± 0.1914 | 0.0603 ± 0.2784 | 0.3974 ± 0.1294 | 0.9025 ± 0.0503 |
| A1_Direct_MLP | 1.2086 ± 0.2301 | 1.2363 ± 0.1980 | 1.0898 ± 0.2266 | 1.1934 ± 0.2529 | 0.9436 ± 0.1977 | -0.0645 ± 0.3222 | 0.3536 ± 0.1428 | 0.8909 ± 0.0585 |
| Y_FiLM_2DLFER | 1.2001 ± 0.2348 | 1.2392 ± 0.2223 | 1.1019 ± 0.2169 | 1.1842 ± 0.2503 | 0.9407 ± 0.2119 | -0.0512 ± 0.3422 | 0.3596 ± 0.1451 | 0.8841 ± 0.0536 |

## FiLM mixing weights

| Target | w_prior | w_opt | w_group | w_time |
| --- | --- | --- | --- | --- |
| CHEMBL203_IC50 | 0.433792 | 0.359479 | 0.264214 | 0.000000 |
| CHEMBL279_IC50 | 0.444115 | 0.349383 | 0.247054 | 0.000000 |
| CHEMBL251_Ki | 0.406455 | 0.404020 | 0.289095 | 0.182774 |
| CHEMBL253_Ki | 0.394581 | 0.343883 | 0.305008 | 0.259617 |
| CHEMBL205_Ki | 0.424925 | 0.404767 | 0.144992 | 0.173541 |
| CHEMBL217_Ki | 0.434383 | 0.285346 | 0.371489 | 0.063458 |
| CHEMBL220_IC50 | 0.407201 | 0.464661 | 0.300169 | 0.000000 |
| CHEMBL325_IC50 | 0.415711 | 0.439235 | 0.212619 | 0.143630 |
| CHEMBL284_IC50 | 0.388143 | 0.418107 | 0.229980 | 0.171380 |
| CHEMBL260_IC50 | 0.398929 | 0.363928 | 0.234378 | 0.219106 |
| Mean ± SD | 0.414824 ± 0.018873 | 0.383281 ± 0.052801 | 0.259900 ± 0.061581 | 0.121351 ± 0.097581 |

## Similarity strata

Each cell shows pooled RMSE / mean target RMSE ± target SD. Pooled RMSE is calculated for each seed over every molecule in the stratum and then averaged over the three seeds.

| Model | s_max < 0.50 (n=6413) | 0.50 ≤ s_max < 0.70 (n=4167) | s_max ≥ 0.70 (n=1196) |
| --- | --- | --- | --- |
| E_Multi_CatBoost_TimeOptW | 1.2886 / 1.2261 ± 0.2470 | 0.9845 / 1.0100 ± 0.2204 | 0.8934 / 0.8641 ± 0.2187 |
| E_Multi_CatBoost_GroupOptW | 1.2550 / 1.2171 ± 0.2197 | 0.9787 / 1.0114 ± 0.2233 | 0.8981 / 0.8643 ± 0.2257 |
| E_Multi_CatBoost_OptW | 1.2564 / 1.2239 ± 0.2198 | 0.9799 / 1.0136 ± 0.2241 | 0.9007 / 0.8661 ± 0.2285 |
| E_Multi_DirectMLP_OptW | 1.2604 / 1.2416 ± 0.2185 | 0.9847 / 1.0179 ± 0.2209 | 0.9112 / 0.8719 ± 0.2404 |
| E_Multi_DirectMLP_GroupOptW | 1.2603 / 1.2399 ± 0.2188 | 0.9853 / 1.0200 ± 0.2217 | 0.9105 / 0.8704 ± 0.2398 |
| K_Multi_SVR | 1.2470 / 1.2336 ± 0.2116 | 0.9845 / 1.0208 ± 0.2215 | 0.9138 / 0.8758 ± 0.2372 |
| E_Multi_FiLM_TimeOptW | 1.2466 / 1.2339 ± 0.2131 | 0.9822 / 1.0148 ± 0.2195 | 0.9120 / 0.8714 ± 0.2396 |
| E_Multi_DirectMLP_TimeOptW | 1.2525 / 1.2473 ± 0.2209 | 0.9827 / 1.0183 ± 0.2191 | 0.9164 / 0.8784 ± 0.2434 |
| E_Multi_FiLM_GroupOptW | 1.2661 / 1.2427 ± 0.2212 | 0.9865 / 1.0172 ± 0.2186 | 0.9109 / 0.8720 ± 0.2368 |
| B1_CatBoost | 1.3278 / 1.2193 ± 0.2525 | 1.0112 / 1.0341 ± 0.2217 | 0.9019 / 0.8841 ± 0.1998 |
| E_Multi_FiLM_OptW | 1.2774 / 1.2513 ± 0.2253 | 0.9914 / 1.0181 ± 0.2179 | 0.9128 / 0.8741 ± 0.2396 |
| E_Multi_FiLM_PriorN | 1.2836 / 1.2535 ± 0.2281 | 0.9944 / 1.0206 ± 0.2177 | 0.9137 / 0.8752 ± 0.2383 |
| K_RBF_SVM | 1.2959 / 1.2224 ± 0.2356 | 0.9997 / 1.0193 ± 0.2071 | 0.9263 / 0.8773 ± 0.2448 |
| E_Multi_FiLM | 1.2931 / 1.2613 ± 0.2317 | 0.9994 / 1.0236 ± 0.2167 | 0.9168 / 0.8784 ± 0.2394 |
| A1_Direct_MLP | 1.3690 / 1.3388 ± 0.2508 | 1.0587 / 1.0893 ± 0.2211 | 0.9627 / 0.9224 ± 0.2482 |
| Y_FiLM_2DLFER | 1.3816 / 1.3331 ± 0.2570 | 1.0593 / 1.0723 ± 0.2132 | 0.9576 / 0.9226 ± 0.2433 |

## Paired comparisons

Each comparison uses ten paired target means, a two-sided Wilcoxon signed-rank test, and 5,000 bootstrap resamples of the target differences. P-values are unadjusted. Differences are model minus comparator.

### Overall RMSE

| Model | Comparator | W/T/L | Mean Δ | 95% CI | p |
| --- | --- | --- | --- | --- | --- |
| E_Multi_FiLM_TimeOptW | K_RBF_SVM | 3/0/7 | +0.003922 | [-0.039232, +0.038584] | 0.375 |
| E_Multi_FiLM_TimeOptW | K_Multi_SVR | 4/3/3 | -0.001818 | [-0.005090, +0.001365] | 0.46875 |
| E_Multi_FiLM_TimeOptW | E_Multi_FiLM | 10/0/0 | -0.021101 | [-0.039235, -0.008501] | 0.001953125 |
| E_Multi_FiLM_TimeOptW | E_Multi_FiLM_OptW | 9/0/1 | -0.012494 | [-0.024727, -0.003906] | 0.005859375 |
| E_Multi_FiLM_TimeOptW | E_Multi_DirectMLP_TimeOptW | 6/3/1 | -0.009304 | [-0.017340, -0.002337] | 0.046875 |
| E_Multi_FiLM_TimeOptW | E_Multi_CatBoost_TimeOptW | 4/0/6 | +0.001853 | [-0.032658, +0.027070] | 0.375 |
| E_Multi_FiLM_PriorN | K_RBF_SVM | 3/0/7 | +0.018817 | [-0.010474, +0.045965] | 0.16015625 |
| E_Multi_FiLM_PriorN | K_Multi_SVR | 4/0/6 | +0.013077 | [+0.000078, +0.030001] | 0.130859375 |
| E_Multi_FiLM_PriorN | E_Multi_FiLM | 10/0/0 | -0.006206 | [-0.009324, -0.003667] | 0.001953125 |
| E_Multi_FiLM_PriorN | E_Multi_FiLM_OptW | 4/0/6 | +0.002401 | [-0.000908, +0.006254] | 0.431640625 |
| E_Multi_FiLM_PriorN | E_Multi_DirectMLP_TimeOptW | 5/0/5 | +0.005591 | [-0.009939, +0.024389] | 0.6953125 |
| E_Multi_FiLM_PriorN | E_Multi_CatBoost_TimeOptW | 3/0/7 | +0.016747 | [-0.006074, +0.037324] | 0.232421875 |
| E_Multi_FiLM_GroupOptW | K_RBF_SVM | 3/0/7 | +0.010450 | [-0.024572, +0.041123] | 0.322265625 |
| E_Multi_FiLM_GroupOptW | K_Multi_SVR | 4/0/6 | +0.004711 | [-0.003414, +0.014865] | 0.556640625 |
| E_Multi_FiLM_GroupOptW | E_Multi_FiLM | 10/0/0 | -0.014572 | [-0.024301, -0.007008] | 0.001953125 |
| E_Multi_FiLM_GroupOptW | E_Multi_FiLM_OptW | 7/0/3 | -0.005966 | [-0.011145, -0.001259] | 0.064453125 |
| E_Multi_FiLM_GroupOptW | E_Multi_DirectMLP_TimeOptW | 5/0/5 | -0.002775 | [-0.014763, +0.010339] | 0.6953125 |
| E_Multi_FiLM_GroupOptW | E_Multi_CatBoost_TimeOptW | 3/0/7 | +0.008381 | [-0.018136, +0.030523] | 0.322265625 |

### Cliff RMSE

| Model | Comparator | W/T/L | Mean Δ | 95% CI | p |
| --- | --- | --- | --- | --- | --- |
| E_Multi_FiLM_TimeOptW | K_RBF_SVM | 5/0/5 | -0.005313 | [-0.060572, +0.033199] | 0.76953125 |
| E_Multi_FiLM_TimeOptW | K_Multi_SVR | 3/3/4 | +0.000230 | [-0.002916, +0.003247] | 0.8125 |
| E_Multi_FiLM_TimeOptW | E_Multi_FiLM | 9/0/1 | -0.022046 | [-0.041430, -0.008240] | 0.009765625 |
| E_Multi_FiLM_TimeOptW | E_Multi_FiLM_OptW | 8/0/2 | -0.012917 | [-0.026332, -0.003115] | 0.02734375 |
| E_Multi_FiLM_TimeOptW | E_Multi_DirectMLP_TimeOptW | 4/3/3 | -0.007573 | [-0.017915, +0.000970] | 0.46875 |
| E_Multi_FiLM_TimeOptW | E_Multi_CatBoost_TimeOptW | 4/0/6 | +0.000937 | [-0.045235, +0.036180] | 0.556640625 |
| E_Multi_FiLM_PriorN | K_RBF_SVM | 3/0/7 | +0.010407 | [-0.028661, +0.039662] | 0.275390625 |
| E_Multi_FiLM_PriorN | K_Multi_SVR | 3/0/7 | +0.015950 | [+0.002691, +0.033453] | 0.048828125 |
| E_Multi_FiLM_PriorN | E_Multi_FiLM | 10/0/0 | -0.006326 | [-0.009329, -0.003703] | 0.001953125 |
| E_Multi_FiLM_PriorN | E_Multi_FiLM_OptW | 3/0/7 | +0.002803 | [-0.000187, +0.006596] | 0.322265625 |
| E_Multi_FiLM_PriorN | E_Multi_DirectMLP_TimeOptW | 4/0/6 | +0.008146 | [-0.009658, +0.028570] | 0.4921875 |
| E_Multi_FiLM_PriorN | E_Multi_CatBoost_TimeOptW | 3/0/7 | +0.016656 | [-0.017692, +0.047745] | 0.232421875 |
| E_Multi_FiLM_GroupOptW | K_RBF_SVM | 4/0/6 | +0.000750 | [-0.045833, +0.034765] | 0.556640625 |
| E_Multi_FiLM_GroupOptW | K_Multi_SVR | 3/0/7 | +0.006293 | [-0.002129, +0.016845] | 0.232421875 |
| E_Multi_FiLM_GroupOptW | E_Multi_FiLM | 10/0/0 | -0.015983 | [-0.025879, -0.008246] | 0.001953125 |
| E_Multi_FiLM_GroupOptW | E_Multi_FiLM_OptW | 8/0/2 | -0.006854 | [-0.011503, -0.002315] | 0.01953125 |
| E_Multi_FiLM_GroupOptW | E_Multi_DirectMLP_TimeOptW | 4/0/6 | -0.001510 | [-0.015157, +0.012398] | 1 |
| E_Multi_FiLM_GroupOptW | E_Multi_CatBoost_TimeOptW | 4/0/6 | +0.007000 | [-0.030881, +0.038809] | 0.431640625 |

### Prospective cliff RMSE

| Model | Comparator | W/T/L | Mean Δ | 95% CI | p |
| --- | --- | --- | --- | --- | --- |
| E_Multi_FiLM_TimeOptW | K_RBF_SVM | 6/0/4 | -0.009085 | [-0.030424, +0.007596] | 0.556640625 |
| E_Multi_FiLM_TimeOptW | K_Multi_SVR | 3/3/4 | +0.002588 | [-0.001644, +0.008318] | 0.578125 |
| E_Multi_FiLM_TimeOptW | E_Multi_FiLM | 9/0/1 | -0.014040 | [-0.025437, -0.003227] | 0.037109375 |
| E_Multi_FiLM_TimeOptW | E_Multi_FiLM_OptW | 8/0/2 | -0.007602 | [-0.016362, +0.000418] | 0.10546875 |
| E_Multi_FiLM_TimeOptW | E_Multi_DirectMLP_TimeOptW | 3/3/4 | -0.001783 | [-0.010836, +0.005115] | 0.9375 |
| E_Multi_FiLM_TimeOptW | E_Multi_CatBoost_TimeOptW | 2/0/8 | +0.018759 | [+0.006103, +0.033285] | 0.01953125 |
| E_Multi_FiLM_PriorN | K_RBF_SVM | 5/0/5 | -0.000639 | [-0.025693, +0.021601] | 0.845703125 |
| E_Multi_FiLM_PriorN | K_Multi_SVR | 2/0/8 | +0.011034 | [-0.000387, +0.024242] | 0.16015625 |
| E_Multi_FiLM_PriorN | E_Multi_FiLM | 9/0/1 | -0.005594 | [-0.009097, -0.002946] | 0.00390625 |
| E_Multi_FiLM_PriorN | E_Multi_FiLM_OptW | 4/0/6 | +0.000844 | [-0.001582, +0.003522] | 0.76953125 |
| E_Multi_FiLM_PriorN | E_Multi_DirectMLP_TimeOptW | 3/0/7 | +0.006663 | [-0.001556, +0.014230] | 0.16015625 |
| E_Multi_FiLM_PriorN | E_Multi_CatBoost_TimeOptW | 0/0/10 | +0.027205 | [+0.013809, +0.044390] | 0.001953125 |
| E_Multi_FiLM_GroupOptW | K_RBF_SVM | 6/0/4 | -0.006553 | [-0.029235, +0.012369] | 0.845703125 |
| E_Multi_FiLM_GroupOptW | K_Multi_SVR | 4/0/6 | +0.005120 | [-0.002426, +0.013435] | 0.375 |
| E_Multi_FiLM_GroupOptW | E_Multi_FiLM | 8/0/2 | -0.011508 | [-0.020211, -0.004688] | 0.013671875 |
| E_Multi_FiLM_GroupOptW | E_Multi_FiLM_OptW | 7/0/3 | -0.005070 | [-0.012012, +0.000031] | 0.193359375 |
| E_Multi_FiLM_GroupOptW | E_Multi_DirectMLP_TimeOptW | 3/0/7 | +0.000749 | [-0.007978, +0.008714] | 0.625 |
| E_Multi_FiLM_GroupOptW | E_Multi_CatBoost_TimeOptW | 2/0/8 | +0.021291 | [+0.009634, +0.034629] | 0.009765625 |

### Non-cliff RMSE

| Model | Comparator | W/T/L | Mean Δ | 95% CI | p |
| --- | --- | --- | --- | --- | --- |
| E_Multi_FiLM_TimeOptW | K_RBF_SVM | 4/0/6 | +0.008605 | [-0.027941, +0.042415] | 0.4921875 |
| E_Multi_FiLM_TimeOptW | K_Multi_SVR | 4/3/3 | -0.003002 | [-0.007371, +0.000972] | 0.296875 |
| E_Multi_FiLM_TimeOptW | E_Multi_FiLM | 7/0/3 | -0.019778 | [-0.037997, -0.005564] | 0.02734375 |
| E_Multi_FiLM_TimeOptW | E_Multi_FiLM_OptW | 7/0/3 | -0.011720 | [-0.024271, -0.001869] | 0.048828125 |
| E_Multi_FiLM_TimeOptW | E_Multi_DirectMLP_TimeOptW | 6/3/1 | -0.009031 | [-0.017456, -0.001918] | 0.046875 |
| E_Multi_FiLM_TimeOptW | E_Multi_CatBoost_TimeOptW | 3/0/7 | +0.005309 | [-0.023974, +0.026441] | 0.232421875 |
| E_Multi_FiLM_PriorN | K_RBF_SVM | 3/0/7 | +0.022540 | [-0.003538, +0.050704] | 0.16015625 |
| E_Multi_FiLM_PriorN | K_Multi_SVR | 3/0/7 | +0.010933 | [-0.004212, +0.028797] | 0.375 |
| E_Multi_FiLM_PriorN | E_Multi_FiLM | 9/0/1 | -0.005843 | [-0.009264, -0.002805] | 0.00390625 |
| E_Multi_FiLM_PriorN | E_Multi_FiLM_OptW | 6/0/4 | +0.002215 | [-0.001275, +0.006178] | 0.76953125 |
| E_Multi_FiLM_PriorN | E_Multi_DirectMLP_TimeOptW | 5/0/5 | +0.004904 | [-0.010235, +0.023498] | 0.845703125 |
| E_Multi_FiLM_PriorN | E_Multi_CatBoost_TimeOptW | 2/0/8 | +0.019244 | [+0.002591, +0.034420] | 0.048828125 |
| E_Multi_FiLM_GroupOptW | K_RBF_SVM | 4/0/6 | +0.015205 | [-0.014778, +0.045492] | 0.275390625 |
| E_Multi_FiLM_GroupOptW | K_Multi_SVR | 4/0/6 | +0.003597 | [-0.005844, +0.014357] | 0.6953125 |
| E_Multi_FiLM_GroupOptW | E_Multi_FiLM | 7/0/3 | -0.013179 | [-0.023558, -0.004112] | 0.037109375 |
| E_Multi_FiLM_GroupOptW | E_Multi_FiLM_OptW | 6/0/4 | -0.005121 | [-0.011028, +0.000494] | 0.232421875 |
| E_Multi_FiLM_GroupOptW | E_Multi_DirectMLP_TimeOptW | 6/0/4 | -0.002431 | [-0.014605, +0.010538] | 0.625 |
| E_Multi_FiLM_GroupOptW | E_Multi_CatBoost_TimeOptW | 3/0/7 | +0.011908 | [-0.009609, +0.029462] | 0.232421875 |

### MAE

| Model | Comparator | W/T/L | Mean Δ | 95% CI | p |
| --- | --- | --- | --- | --- | --- |
| E_Multi_FiLM_TimeOptW | K_RBF_SVM | 3/0/7 | -0.002270 | [-0.038373, +0.021690] | 0.275390625 |
| E_Multi_FiLM_TimeOptW | K_Multi_SVR | 4/3/3 | -0.001364 | [-0.004157, +0.001472] | 0.46875 |
| E_Multi_FiLM_TimeOptW | E_Multi_FiLM | 9/0/1 | -0.017903 | [-0.035705, -0.005743] | 0.00390625 |
| E_Multi_FiLM_TimeOptW | E_Multi_FiLM_OptW | 7/0/3 | -0.011238 | [-0.023828, -0.002441] | 0.02734375 |
| E_Multi_FiLM_TimeOptW | E_Multi_DirectMLP_TimeOptW | 5/3/2 | -0.006248 | [-0.013229, -0.001074] | 0.078125 |
| E_Multi_FiLM_TimeOptW | E_Multi_CatBoost_TimeOptW | 3/0/7 | -0.003397 | [-0.034397, +0.018146] | 0.431640625 |
| E_Multi_FiLM_PriorN | K_RBF_SVM | 2/0/8 | +0.010817 | [-0.011454, +0.027865] | 0.193359375 |
| E_Multi_FiLM_PriorN | K_Multi_SVR | 3/0/7 | +0.011724 | [-0.000482, +0.028280] | 0.232421875 |
| E_Multi_FiLM_PriorN | E_Multi_FiLM | 10/0/0 | -0.004815 | [-0.007591, -0.002492] | 0.001953125 |
| E_Multi_FiLM_PriorN | E_Multi_FiLM_OptW | 4/0/6 | +0.001849 | [-0.000831, +0.005207] | 0.556640625 |
| E_Multi_FiLM_PriorN | E_Multi_DirectMLP_TimeOptW | 3/0/7 | +0.006839 | [-0.007818, +0.024981] | 0.4921875 |
| E_Multi_FiLM_PriorN | E_Multi_CatBoost_TimeOptW | 3/0/7 | +0.009690 | [-0.009083, +0.026178] | 0.232421875 |
| E_Multi_FiLM_GroupOptW | K_RBF_SVM | 3/0/7 | +0.003747 | [-0.023872, +0.023569] | 0.275390625 |
| E_Multi_FiLM_GroupOptW | K_Multi_SVR | 4/0/6 | +0.004654 | [-0.003031, +0.015210] | 0.556640625 |
| E_Multi_FiLM_GroupOptW | E_Multi_FiLM | 9/0/1 | -0.011886 | [-0.020828, -0.004901] | 0.00390625 |
| E_Multi_FiLM_GroupOptW | E_Multi_FiLM_OptW | 7/0/3 | -0.005221 | [-0.009920, -0.000915] | 0.064453125 |
| E_Multi_FiLM_GroupOptW | E_Multi_DirectMLP_TimeOptW | 5/0/5 | -0.000231 | [-0.011118, +0.012213] | 0.76953125 |
| E_Multi_FiLM_GroupOptW | E_Multi_CatBoost_TimeOptW | 3/0/7 | +0.002620 | [-0.019945, +0.020540] | 0.431640625 |

### R²

| Model | Comparator | W/T/L | Mean Δ | 95% CI | p |
| --- | --- | --- | --- | --- | --- |
| E_Multi_FiLM_TimeOptW | K_RBF_SVM | 3/0/7 | +0.004564 | [-0.057945, +0.090166] | 0.4921875 |
| E_Multi_FiLM_TimeOptW | K_Multi_SVR | 4/3/3 | +0.003404 | [-0.001326, +0.008575] | 0.375 |
| E_Multi_FiLM_TimeOptW | E_Multi_FiLM | 10/0/0 | +0.037526 | [+0.013540, +0.075425] | 0.001953125 |
| E_Multi_FiLM_TimeOptW | E_Multi_FiLM_OptW | 9/0/1 | +0.022001 | [+0.006118, +0.047120] | 0.005859375 |
| E_Multi_FiLM_TimeOptW | E_Multi_DirectMLP_TimeOptW | 6/3/1 | +0.014361 | [+0.003620, +0.026988] | 0.046875 |
| E_Multi_FiLM_TimeOptW | E_Multi_CatBoost_TimeOptW | 4/0/6 | +0.004590 | [-0.042803, +0.074376] | 0.431640625 |
| E_Multi_FiLM_PriorN | K_RBF_SVM | 3/0/7 | -0.022584 | [-0.069291, +0.032675] | 0.193359375 |
| E_Multi_FiLM_PriorN | K_Multi_SVR | 4/0/6 | -0.023745 | [-0.058944, +0.000366] | 0.16015625 |
| E_Multi_FiLM_PriorN | E_Multi_FiLM | 10/0/0 | +0.010378 | [+0.005963, +0.016283] | 0.001953125 |
| E_Multi_FiLM_PriorN | E_Multi_FiLM_OptW | 4/0/6 | -0.005148 | [-0.012996, +0.001138] | 0.431640625 |
| E_Multi_FiLM_PriorN | E_Multi_DirectMLP_TimeOptW | 5/0/5 | -0.012788 | [-0.051181, +0.016224] | 0.845703125 |
| E_Multi_FiLM_PriorN | E_Multi_CatBoost_TimeOptW | 3/0/7 | -0.022559 | [-0.057305, +0.018323] | 0.275390625 |
| E_Multi_FiLM_GroupOptW | K_RBF_SVM | 3/0/7 | -0.008049 | [-0.062298, +0.060824] | 0.431640625 |
| E_Multi_FiLM_GroupOptW | K_Multi_SVR | 4/0/6 | -0.009210 | [-0.029940, +0.005820] | 0.6953125 |
| E_Multi_FiLM_GroupOptW | E_Multi_FiLM | 10/0/0 | +0.024913 | [+0.011397, +0.045135] | 0.001953125 |
| E_Multi_FiLM_GroupOptW | E_Multi_FiLM_OptW | 7/0/3 | +0.009387 | [+0.001491, +0.018333] | 0.064453125 |
| E_Multi_FiLM_GroupOptW | E_Multi_DirectMLP_TimeOptW | 5/0/5 | +0.001747 | [-0.022753, +0.023132] | 0.76953125 |
| E_Multi_FiLM_GroupOptW | E_Multi_CatBoost_TimeOptW | 3/0/7 | -0.008024 | [-0.048916, +0.045552] | 0.322265625 |

### Spearman ρ

| Model | Comparator | W/T/L | Mean Δ | 95% CI | p |
| --- | --- | --- | --- | --- | --- |
| E_Multi_FiLM_TimeOptW | K_RBF_SVM | 5/0/5 | +0.005013 | [-0.035314, +0.053898] | 1 |
| E_Multi_FiLM_TimeOptW | K_Multi_SVR | 3/3/4 | +0.001505 | [-0.003103, +0.006777] | 0.8125 |
| E_Multi_FiLM_TimeOptW | E_Multi_FiLM | 7/0/3 | +0.020740 | [+0.003529, +0.047201] | 0.048828125 |
| E_Multi_FiLM_TimeOptW | E_Multi_FiLM_OptW | 7/0/3 | +0.013173 | [+0.001219, +0.031784] | 0.064453125 |
| E_Multi_FiLM_TimeOptW | E_Multi_DirectMLP_TimeOptW | 5/3/2 | +0.007640 | [+0.001426, +0.014623] | 0.109375 |
| E_Multi_FiLM_TimeOptW | E_Multi_CatBoost_TimeOptW | 5/0/5 | +0.009083 | [-0.026310, +0.057966] | 0.921875 |
| E_Multi_FiLM_PriorN | K_RBF_SVM | 5/0/5 | -0.011423 | [-0.044242, +0.021868] | 0.76953125 |
| E_Multi_FiLM_PriorN | K_Multi_SVR | 3/0/7 | -0.014931 | [-0.039625, +0.003631] | 0.232421875 |
| E_Multi_FiLM_PriorN | E_Multi_FiLM | 8/0/2 | +0.004304 | [+0.001692, +0.007782] | 0.013671875 |
| E_Multi_FiLM_PriorN | E_Multi_FiLM_OptW | 6/0/4 | -0.003263 | [-0.008019, +0.000614] | 0.921875 |
| E_Multi_FiLM_PriorN | E_Multi_DirectMLP_TimeOptW | 4/0/6 | -0.008797 | [-0.035152, +0.011010] | 0.76953125 |
| E_Multi_FiLM_PriorN | E_Multi_CatBoost_TimeOptW | 4/0/6 | -0.007353 | [-0.035210, +0.021864] | 0.556640625 |
| E_Multi_FiLM_GroupOptW | K_RBF_SVM | 5/0/5 | -0.003566 | [-0.039317, +0.034755] | 0.845703125 |
| E_Multi_FiLM_GroupOptW | K_Multi_SVR | 4/0/6 | -0.007074 | [-0.022614, +0.005366] | 0.556640625 |
| E_Multi_FiLM_GroupOptW | E_Multi_FiLM | 7/0/3 | +0.012162 | [+0.003173, +0.024852] | 0.02734375 |
| E_Multi_FiLM_GroupOptW | E_Multi_FiLM_OptW | 6/0/4 | +0.004595 | [-0.000387, +0.010392] | 0.16015625 |
| E_Multi_FiLM_GroupOptW | E_Multi_DirectMLP_TimeOptW | 6/0/4 | -0.000939 | [-0.018292, +0.012970] | 0.845703125 |
| E_Multi_FiLM_GroupOptW | E_Multi_CatBoost_TimeOptW | 5/0/5 | +0.000505 | [-0.029013, +0.036207] | 0.845703125 |

### Cliff pair direction accuracy

| Model | Comparator | W/T/L | Mean Δ | 95% CI | p |
| --- | --- | --- | --- | --- | --- |
| E_Multi_FiLM_TimeOptW | K_RBF_SVM | 5/0/5 | -0.002196 | [-0.010664, +0.006036] | 0.625 |
| E_Multi_FiLM_TimeOptW | K_Multi_SVR | 1/5/4 | -0.001614 | [-0.004646, +0.001074] | 0.3125 |
| E_Multi_FiLM_TimeOptW | E_Multi_FiLM | 6/1/3 | +0.004667 | [-0.000948, +0.011647] | 0.359375 |
| E_Multi_FiLM_TimeOptW | E_Multi_FiLM_OptW | 5/2/3 | +0.003499 | [-0.000485, +0.008628] | 0.3125 |
| E_Multi_FiLM_TimeOptW | E_Multi_DirectMLP_TimeOptW | 1/4/5 | -0.001945 | [-0.005617, +0.001663] | 0.3125 |
| E_Multi_FiLM_TimeOptW | E_Multi_CatBoost_TimeOptW | 4/0/6 | -0.003701 | [-0.009848, +0.002428] | 0.375 |
| E_Multi_FiLM_PriorN | K_RBF_SVM | 2/1/7 | -0.005260 | [-0.013847, +0.004316] | 0.42578125 |
| E_Multi_FiLM_PriorN | K_Multi_SVR | 3/1/6 | -0.004677 | [-0.009964, +0.000381] | 0.1640625 |
| E_Multi_FiLM_PriorN | E_Multi_FiLM | 4/4/2 | +0.001604 | [-0.000241, +0.004138] | 0.15625 |
| E_Multi_FiLM_PriorN | E_Multi_FiLM_OptW | 3/6/1 | +0.000435 | [-0.000971, +0.001760] | 0.8125 |
| E_Multi_FiLM_PriorN | E_Multi_DirectMLP_TimeOptW | 3/0/7 | -0.005009 | [-0.010285, +0.000009] | 0.10546875 |
| E_Multi_FiLM_PriorN | E_Multi_CatBoost_TimeOptW | 3/1/6 | -0.006765 | [-0.014345, +0.000769] | 0.1640625 |
| E_Multi_FiLM_GroupOptW | K_RBF_SVM | 4/0/6 | -0.002645 | [-0.011179, +0.005902] | 0.4921875 |
| E_Multi_FiLM_GroupOptW | K_Multi_SVR | 3/1/6 | -0.002062 | [-0.005827, +0.001243] | 0.49609375 |
| E_Multi_FiLM_GroupOptW | E_Multi_FiLM | 6/0/4 | +0.004219 | [-0.001016, +0.010801] | 0.375 |
| E_Multi_FiLM_GroupOptW | E_Multi_FiLM_OptW | 5/2/3 | +0.003050 | [-0.000675, +0.007601] | 0.1953125 |
| E_Multi_FiLM_GroupOptW | E_Multi_DirectMLP_TimeOptW | 3/1/6 | -0.002394 | [-0.006473, +0.001561] | 0.359375 |
| E_Multi_FiLM_GroupOptW | E_Multi_CatBoost_TimeOptW | 5/0/5 | -0.004150 | [-0.010957, +0.002299] | 0.322265625 |
