import glob
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

C = ["Normal", "Aggression", "Theft"]
fs = sorted(glob.glob("artifacts/seeds/cnn_v2/s*/reports/val/predictions.csv"))
assert fs, "No hay predicciones de val"
dfs = [pd.read_csv(f).sort_values("video_id").reset_index(drop=True) for f in fs]
y = dfs[0]["label"].map(C.index).values

print("Por semilla (agresiones predichas como robo / robos predichos como agresión):")
for f, d in zip(fs, dfs):
    cm = confusion_matrix(y, d["pred"].map(C.index), labels=[0, 1, 2])
    print(f"  {f.split('cnn_v2')[1][1:3]}: Agg→Theft {cm[1, 2]} | Theft→Agg {cm[2, 1]} | Agg→Normal {cm[1, 0]}")

P = np.mean([d[["p_Normal", "p_Aggression", "p_Theft"]].values for d in dfs], axis=0)
cm = confusion_matrix(y, P.argmax(1), labels=[0, 1, 2])
print("\nPromedio de las semillas (filas = real, columnas = predicción):")
print(pd.DataFrame(cm, index=C, columns=C))