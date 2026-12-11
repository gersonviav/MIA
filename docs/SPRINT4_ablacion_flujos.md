# Sprint 4: ablación de flujos del modelo propuesto

Notebook: `notebooks/08_ablacion_flujos.ipynb`. Ejecución: `run_ablacion_flujos.ps1`. Referencia: modelo propuesto (cascada de dos flujos, configuración estable del sprint anterior). Test: 203 videos, 5 semillas por configuración.

Hipótesis (planteada antes de correr): el modelo de dos flujos obtiene un F1-macro mayor y un AUC por frame mayor que cada variante de un solo flujo.

## Resultados (media ± desviación)

| config | semillas | f1_macro | f1_Normal | f1_Aggression | f1_Theft | f1_anomalia | auc_video | auc_frame | ap_frame | auc_frame_solo_anomalos | tiou | pct_tiou_0.3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dos flujos (propuesto) | 5 | 0.725 ± 0.050 | 0.914 ± 0.022 | 0.527 ± 0.097 | 0.733 ± 0.041 | 0.794 ± 0.031 | 0.937 ± 0.015 | 0.902 ± 0.007 | 0.444 ± 0.022 | 0.689 ± 0.014 | 0.218 ± 0.013 | 26.4 ± 1.3 |
| Solo apariencia | 5 | 0.680 ± 0.031 | 0.916 ± 0.011 | 0.435 ± 0.069 | 0.691 ± 0.024 | 0.766 ± 0.028 | 0.905 ± 0.013 | 0.830 ± 0.015 | 0.304 ± 0.034 | 0.596 ± 0.012 | 0.164 ± 0.002 | 17.7 ± 1.7 |
| Solo movimiento | 5 | 0.617 ± 0.032 | 0.882 ± 0.021 | 0.357 ± 0.075 | 0.612 ± 0.028 | 0.717 ± 0.024 | 0.894 ± 0.013 | 0.872 ± 0.011 | 0.367 ± 0.022 | 0.704 ± 0.015 | 0.218 ± 0.036 | 32.1 ± 6.1 |

![ablación](../artifacts/experimentos/ablacion_flujos/ablacion_flujos.png)

## Clasificación: bootstrap pareado

| Comparación | Métrica | Δ | IC95_inf | IC95_sup | p_bootstrap |
|---|---|---|---|---|---|
| Propuesto − Solo-apariencia | F1-macro | 0.044256128282182 | -0.0352403381625743 | 0.1225228513525656 | 0.31 |
| Propuesto − Solo-apariencia | F1-Normal | -0.0015163072398112 | -0.0240229029979669 | 0.0193239953092544 | 0.883 |
| Propuesto − Solo-apariencia | F1-Aggression | 0.0921024791773628 | -0.1197191372688102 | 0.2923312766095269 | 0.43 |
| Propuesto − Solo-apariencia | F1-Theft | 0.0421822129089944 | -0.0269733123394779 | 0.116439286342072 | 0.22 |
| Propuesto − Solo-apariencia | F1-anomalía | 0.0278480959231232 | -0.0233071077708903 | 0.0844194936296816 | 0.284 |
| Propuesto − Solo-apariencia | AUC-video | 0.0320251572327044 | 0.0045600628930817 | 0.067138364779874 | 0.022 |
| Propuesto − Solo-apariencia | AP-video | 0.0699825121721269 | 0.0108703634851126 | 0.1301660208037428 | 0.016 |
| Propuesto − Solo-movimiento | F1-macro | 0.1075071603931034 | 0.0413913022823201 | 0.1695688222138054 | 0.004 |
| Propuesto − Solo-movimiento | F1-Normal | 0.0322270259319413 | 0.0088061799276473 | 0.056876496224928 | 0.008 |
| Propuesto − Solo-movimiento | F1-Aggression | 0.1698502631064214 | 0.0113842809846775 | 0.3075162754798866 | 0.037 |
| Propuesto − Solo-movimiento | F1-Theft | 0.1204441921409477 | 0.0479641056081143 | 0.2024432052136435 | 0.0 |
| Propuesto − Solo-movimiento | F1-anomalía | 0.0762604420728794 | 0.0253782142217551 | 0.1283772700110737 | 0.002 |
| Propuesto − Solo-movimiento | AUC-video | 0.0426415094339622 | 0.0095842767295597 | 0.0777720125786161 | 0.011 |
| Propuesto − Solo-movimiento | AP-video | 0.0944994433481216 | 0.0297470259838958 | 0.1560891462753877 | 0.005 |

## Clasificación: McNemar

| Comparación | Nivel | solo_ref_acierta | solo_otro_acierta | p_McNemar |
|---|---|---|---|---|
| Propuesto vs Solo-apariencia | 3 clases | 13 | 6 | 0.1670684814453125 |
| Propuesto vs Solo-apariencia | binaria | 10 | 4 | 0.1795654296875 |
| Propuesto vs Solo-movimiento | 3 clases | 22 | 8 | 0.0161248017102479 |
| Propuesto vs Solo-movimiento | binaria | 15 | 6 | 0.0783538818359375 |

## Localización: t de Welch entre semillas

| comparación | métrica | Δ | p_welch |
|---|---|---|---|
| Propuesto − Solo apariencia | auc_frame | 0.0727 | 0.0001 |
| Propuesto − Solo apariencia | ap_frame | 0.1399 | 0.0001 |
| Propuesto − Solo apariencia | auc_frame_solo_anomalos | 0.0931 | 0.0 |
| Propuesto − Solo apariencia | tiou | 0.0544 | 0.0006 |
| Propuesto − Solo movimiento | auc_frame | 0.0304 | 0.0011 |
| Propuesto − Solo movimiento | ap_frame | 0.0769 | 0.0006 |
| Propuesto − Solo movimiento | auc_frame_solo_anomalos | -0.015 | 0.1433 |
| Propuesto − Solo movimiento | tiou | -0.0001 | 0.9973 |

## Conclusiones

(ver sección 5 del notebook)
