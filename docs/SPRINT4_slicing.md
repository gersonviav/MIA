# Sprint 4: análisis por segmentos del modelo propuesto

Notebook: `notebooks/07_slicing.ipynb`. Modelo: cascada con especialista MIL (5 semillas). Localización: `vad localize` de la primera etapa. Test: 203 videos.

## Subcategoría

| grupo | n | n_delito | f1_macro | f1_anomalia | acierto | falsa_alarma | delito_detectado | tipo_correcto | tiou_medio | pct_tiou_0.3 | auc_frame | ap_frame |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Todos | 203 | 53 | 0.725 | 0.794 | 85.0 | 12.3 | 88.3 | 86.5 | 0.218 | 26.4 | 0.899 | 0.358 |
| Abuse | 2 | 2 | — | — | 0.0 | — | 50.0 | 0.0 | 0.013 | 0.0 | 0.582 | 0.084 |
| Assault | 3 | 3 | — | — | 60.0 | — | 100.0 | 60.0 | 0.347 | 33.3 | 0.75 | 0.55 |
| Burglary | 12 | 12 | — | — | 75.0 | — | 91.7 | 76.7 | 0.255 | 26.7 | 0.674 | 0.482 |
| Fighting | 5 | 5 | — | — | 76.0 | — | 100.0 | 76.0 | 0.343 | 68.0 | 0.523 | 0.415 |
| Normal | 150 | 0 | — | — | 87.7 | 12.3 | — | — | — | — | — | — |
| Robbery | 5 | 5 | — | — | 92.0 | — | 92.0 | 100.0 | 0.397 | 44.0 | 0.794 | 0.708 |
| Shoplifting | 21 | 21 | — | — | 86.7 | — | 86.7 | 100.0 | 0.124 | 13.3 | 0.621 | 0.132 |
| Stealing | 5 | 5 | — | — | 72.0 | — | 80.0 | 90.0 | 0.227 | 28.0 | 0.726 | 0.674 |

## Brillo medio

| grupo | n | n_delito | f1_macro | f1_anomalia | acierto | falsa_alarma | delito_detectado | tipo_correcto | tiou_medio | pct_tiou_0.3 | auc_frame | ap_frame |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Todos | 203 | 53 | 0.725 | 0.794 | 85.0 | 12.3 | 88.3 | 86.5 | 0.218 | 26.4 | 0.899 | 0.358 |
| bajo (36–79) | 68 | 13 | 0.758 | 0.754 | 86.2 | 14.9 | 96.9 | 93.8 | 0.25 | 32.3 | 0.915 | 0.284 |
| medio (79–99) | 67 | 16 | 0.683 | 0.737 | 83.3 | 14.5 | 85.0 | 85.3 | 0.171 | 21.2 | 0.88 | 0.147 |
| alto (99–159) | 68 | 24 | 0.72 | 0.869 | 85.6 | 6.4 | 85.8 | 82.9 | 0.232 | 26.7 | 0.915 | 0.589 |

## Nitidez

| grupo | n | n_delito | f1_macro | f1_anomalia | acierto | falsa_alarma | delito_detectado | tipo_correcto | tiou_medio | pct_tiou_0.3 | auc_frame | ap_frame |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Todos | 203 | 53 | 0.725 | 0.794 | 85.0 | 12.3 | 88.3 | 86.5 | 0.218 | 26.4 | 0.899 | 0.358 |
| bajo (138–1677) | 68 | 19 | 0.664 | 0.768 | 80.0 | 14.3 | 85.3 | 74.4 | 0.251 | 29.5 | 0.886 | 0.445 |
| medio (1677–2834) | 67 | 17 | 0.847 | 0.867 | 91.0 | 7.6 | 92.9 | 93.8 | 0.27 | 38.8 | 0.904 | 0.305 |
| alto (2834–12447) | 68 | 17 | 0.54 | 0.754 | 84.1 | 14.9 | 87.1 | 93.3 | 0.129 | 10.6 | 0.872 | 0.318 |

## Color

| grupo | n | n_delito | f1_macro | f1_anomalia | acierto | falsa_alarma | delito_detectado | tipo_correcto | tiou_medio | pct_tiou_0.3 | auc_frame | ap_frame |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Todos | 203 | 53 | 0.725 | 0.794 | 85.0 | 12.3 | 88.3 | 86.5 | 0.218 | 26.4 | 0.899 | 0.358 |
| color | 189 | 46 | 0.721 | 0.78 | 85.1 | 11.7 | 87.0 | 85.2 | 0.201 | 24.8 | 0.901 | 0.297 |
| monocromático | 14 | 7 | — | 0.886 | 84.3 | 22.9 | 97.1 | 94.3 | 0.334 | 37.1 | 0.848 | 0.667 |

## Duración del video (s)

| grupo | n | n_delito | f1_macro | f1_anomalia | acierto | falsa_alarma | delito_detectado | tipo_correcto | tiou_medio | pct_tiou_0.3 | auc_frame | ap_frame |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Todos | 203 | 53 | 0.725 | 0.794 | 85.0 | 12.3 | 88.3 | 86.5 | 0.218 | 26.4 | 0.899 | 0.358 |
| corto (7–42) | 68 | 7 | 0.666 | 0.551 | 87.1 | 11.1 | 74.3 | 83.3 | 0.129 | 8.6 | 0.864 | 0.253 |
| medio (42–91) | 67 | 24 | 0.7 | 0.849 | 83.9 | 9.8 | 86.7 | 84.5 | 0.212 | 25.8 | 0.863 | 0.37 |
| largo (91–3600) | 68 | 22 | 0.761 | 0.832 | 84.1 | 16.1 | 94.5 | 89.5 | 0.254 | 32.7 | 0.913 | 0.38 |

## Duración del evento (s, solo delitos)

| grupo | n | n_delito | f1_macro | f1_anomalia | acierto | falsa_alarma | delito_detectado | tipo_correcto | tiou_medio | pct_tiou_0.3 | auc_frame | ap_frame |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Todos | 53 | 53 | — | — | 77.4 | — | 88.3 | 86.5 | 0.218 | 26.4 | 0.683 | 0.387 |
| breve (2–9) | 21 | 21 | — | — | 72.4 | — | 81.0 | 85.6 | 0.084 | 1.9 | 0.552 | 0.075 |
| medio (9–21) | 14 | 14 | — | — | 84.3 | — | 94.3 | 90.0 | 0.218 | 28.6 | 0.64 | 0.244 |
| largo (21–230) | 18 | 18 | — | — | 77.8 | — | 92.2 | 84.7 | 0.374 | 53.3 | 0.676 | 0.487 |

## Fracción del video que ocupa el evento (%, solo delitos)

| grupo | n | n_delito | f1_macro | f1_anomalia | acierto | falsa_alarma | delito_detectado | tipo_correcto | tiou_medio | pct_tiou_0.3 | auc_frame | ap_frame |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Todos | 53 | 53 | — | — | 77.4 | — | 88.3 | 86.5 | 0.218 | 26.4 | 0.683 | 0.387 |
| chica (1–13) | 18 | 18 | — | — | 77.8 | — | 87.8 | 88.8 | 0.071 | 1.1 | 0.615 | 0.079 |
| media (13–26) | 17 | 17 | — | — | 82.4 | — | 90.6 | 91.2 | 0.209 | 20.0 | 0.68 | 0.469 |
| grande (26–85) | 18 | 18 | — | — | 72.2 | — | 86.7 | 80.0 | 0.374 | 57.8 | 0.717 | 0.702 |

## Peor frente a mejor grupo (Fisher exacto)

| segmento | peor | acierto_peor | n_peor | mejor | acierto_mejor | n_mejor | p_fisher |
|---|---|---|---|---|---|---|---|
| Subcategoría | Stealing | 80.0 | 5 | Robbery | 100.0 | 5 | 1.0 |
| Brillo medio | medio (79–99) | 83.6 | 67 | bajo (36–79) | 91.2 | 68 | 0.205 |
| Nitidez | bajo (138–1677) | 82.4 | 68 | medio (1677–2834) | 94.0 | 67 | 0.06 |
| Color | monocromático | 92.9 | 14 | color | 86.8 | 189 | 1.0 |
| Duración del video (s) | medio (42–91) | 86.6 | 67 | corto (7–42) | 89.7 | 68 | 0.605 |

## Videos que fallan en la mayoría de semillas (26)

| video_id | label | subcategoria | acierto | p_normal | tiou | brightness | sharpness | is_monochrome | duration_s | dur_evento_s |
|---|---|---|---|---|---|---|---|---|---|---|
| Abuse028_x264 | Aggression | Abuse | 0.0 | 0.016 | 0.025 | 78.773 | 3811.125 | False | 47.067 | 2.5 |
| Abuse030_x264 | Aggression | Abuse | 0.0 | 0.958 | 0.0 | 137.584 | 738.223 | False | 51.467 | 2.9 |
| Fighting042_x264 | Aggression | Fighting | 0.0 | 0.0 | 0.453 | 136.516 | 1138.013 | False | 74.567 | 30.3 |
| Assault006_x264 | Aggression | Assault | 0.2 | 0.0 | 0.853 | 117.163 | 1170.888 | False | 269.867 | 230.4 |
| Normal_Videos_019_x264 | Normal | Normal | 0.0 | 0.01 | — | 90.29 | 3224.204 | False | 94.767 | — |
| Normal_Videos_059_x264 | Normal | Normal | 0.0 | 0.029 | — | 108.01 | 4609.144 | False | 61.167 | — |
| Normal_Videos_478_x264 | Normal | Normal | 0.0 | 0.009 | — | 74.549 | 1376.855 | False | 150.067 | — |
| Normal_Videos_868_x264 | Normal | Normal | 0.0 | 0.092 | — | 52.836 | 2228.916 | False | 80.033 | — |
| Normal_Videos_878_x264 | Normal | Normal | 0.0 | 0.04 | — | 94.016 | 638.513 | False | 8.833 | — |
| Normal_Videos_879_x264 | Normal | Normal | 0.0 | 0.021 | — | 84.071 | 4107.529 | False | 38.1 | — |
| Normal_Videos_884_x264 | Normal | Normal | 0.0 | 0.002 | — | 109.806 | 3856.114 | False | 300.967 | — |
| Normal_Videos_901_x264 | Normal | Normal | 0.0 | 0.016 | — | 93.643 | 507.607 | False | 39.0 | — |
| Normal_Videos_189_x264 | Normal | Normal | 0.2 | 0.126 | — | 47.889 | 670.854 | False | 24.567 | — |
| Normal_Videos_885_x264 | Normal | Normal | 0.2 | 0.192 | — | 74.081 | 4741.612 | False | 15.8 | — |
| Normal_Videos_925_x264 | Normal | Normal | 0.2 | 0.27 | — | 94.193 | 812.156 | True | 257.533 | — |
| Normal_Videos_042_x264 | Normal | Normal | 0.4 | 0.46 | — | 95.527 | 5428.375 | False | 105.133 | — |
| Normal_Videos_874_x264 | Normal | Normal | 0.4 | 0.426 | — | 74.252 | 2305.822 | False | 140.867 | — |
| Normal_Videos_924_x264 | Normal | Normal | 0.4 | 0.367 | — | 86.569 | 3345.364 | False | 3599.9 | — |
| Burglary092_x264 | Theft | Burglary | 0.0 | 0.764 | 0.0 | 94.007 | 1212.01 | False | 20.833 | 6.0 |
| Shoplifting033_x264 | Theft | Shoplifting | 0.0 | 0.977 | 0.0 | 125.118 | 3122.069 | False | 29.967 | 4.0 |
| Shoplifting039_x264 | Theft | Shoplifting | 0.0 | 1.0 | 0.0 | 96.218 | 2386.128 | False | 93.433 | 5.0 |
| Stealing062_x264 | Theft | Stealing | 0.0 | 0.827 | 0.0 | 136.776 | 3790.17 | False | 52.0 | 23.0 |
| Burglary005_x264 | Theft | Burglary | 0.4 | 0.008 | 0.075 | 121.969 | 1811.109 | False | 257.633 | 11.0 |
| Burglary017_x264 | Theft | Burglary | 0.4 | 0.0 | 0.256 | 112.551 | 926.297 | False | 70.433 | 15.0 |
| Burglary033_x264 | Theft | Burglary | 0.4 | 0.0 | 0.198 | 36.458 | 1177.017 | False | 41.967 | 9.0 |
| Shoplifting027_x264 | Theft | Shoplifting | 0.4 | 0.593 | 0.0 | 93.553 | 1029.102 | False | 62.433 | 10.7 |
