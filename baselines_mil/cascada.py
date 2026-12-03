"""
Ensamble en cascada (sprint de mejoras): M0 + especialista Aggression vs Theft.

Idea (la del profesor):
    etapa 1: M0 (cnn_v2) decide si el video es Normal o tiene un delito  -> P(Normal), P(delito) = 1 - P(Normal)
    etapa 2: un especialista entrenado SOLO con videos de delito decide el tipo -> q(Aggression), q(Theft)

Las dos etapas se combinan como probabilidad jerárquica:
    P(Normal)     = p_N
    P(Aggression) = (1 - p_N) * q_A
    P(Theft)      = (1 - p_N) * q_T
y la clase final es el argmax. La puntuación de anomalía (1 - p_N) y las puntuaciones por snippet son las de M0,
así que el AUC/AP por video y por frame no cambian: la cascada solo ataca la confusión Aggression <-> Theft.

Especialistas disponibles (--esp):
    logreg : regresión logística sobre las features congeladas de M0 (rgb + mot). Elige en validación el pooling
             temporal (mean, mean+max, top-k snippets con más movimiento) y C. Determinista.
    mil    : red MIL pequeña (proyección + Transformer de 1 capa + attention pooling) sobre 32 segmentos,
             entrenada con 2 clases. Una semilla por cada semilla de M0.

Todo se elige con validación; el test se usa una sola vez. Ejecutar desde la raíz de MIA:

    python baselines_mil/cascada.py --esp logreg
    python baselines_mil/cascada.py --esp mil

Salidas en artifacts/seeds/cascada_<esp>_v2/:
    s{k}/reports/test/predictions.csv   (mismo formato que M0, entra directo a compare.py)
    resumen.csv, por_semilla.csv, confusion_*.png, errores_subcategoria.csv, especialista_val.json, resumen.md
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

CLASES = ["Normal", "Aggression", "Theft"]
CID = {c: i for i, c in enumerate(CLASES)}


# ----------------------------------------------------------------------------- datos
def cargar_manifest(path):
    df = pd.read_csv(path)
    col_v = next(c for c in ("video_id", "video", "name") if c in df.columns)
    df = df.rename(columns={col_v: "video_id"})
    if "label" in df.columns and not pd.api.types.is_numeric_dtype(df["label"]):
        df["y"] = df["label"].map(CID)
    elif "y" not in df.columns:
        raise ValueError(f"El manifest necesita la columna label (texto) o y; tiene {list(df.columns)}")
    assert df["y"].notna().all(), "Hay etiquetas fuera de Normal/Aggression/Theft en el manifest"
    df["y"] = df["y"].astype(int)
    return df[["video_id", "split", "y"]].reset_index(drop=True)


def cargar_feats(path, keys):
    z = np.load(path, allow_pickle=True)
    partes = [np.asarray(z[k], dtype=np.float32).reshape(len(z[k]), -1) for k in keys if k in z.files]
    if not partes:
        raise KeyError(f"{path.name}: no tiene {keys} (arrays: {z.files})")
    T = min(len(p) for p in partes)
    dims = [p.shape[1] for p in partes]
    return np.concatenate([p[:T] for p in partes], axis=1), dims


def subcategoria(video_id):
    m = re.match(r"([A-Za-z_]+?)_?\d", video_id)
    return m.group(1).rstrip("_") if m else video_id


# ----------------------------------------------------------------------------- pooling
def segmentar(F, L):
    """Lleva una secuencia (T, D) a L segmentos promediando tramos contiguos (como M0)."""
    T = len(F)
    if T >= L:
        cortes = np.linspace(0, T, L + 1).astype(int)
        return np.stack([F[a:max(b, a + 1)].mean(0) for a, b in zip(cortes[:-1], cortes[1:])])
    return F[np.linspace(0, T - 1, L).round().astype(int)]


def pool(F, modo, dims, k=8):
    if modo == "mean":
        return F.mean(0)
    if modo == "meanmax":
        return np.concatenate([F.mean(0), F.max(0)])
    if modo == "topk_mot":
        # snippets con más energía en el flujo de movimiento (idea de RTFM: el evento tiene mayor magnitud)
        mot = F[:, dims[0]:] if len(dims) > 1 else F
        idx = np.argsort(-np.linalg.norm(mot, axis=1))[: min(k, len(F))]
        return np.concatenate([F.mean(0), F[idx].mean(0)])
    raise ValueError(modo)


def f1_2c(y, p):
    return f1_score(y, p, average="macro", labels=[0, 1], zero_division=0)


# ----------------------------------------------------------------------------- especialistas
def esp_logreg(F, dims, y_bin, idx_tr, idx_va, Cs, poolings):
    mejor = None
    log = []
    for modo in poolings:
        X = np.stack([pool(f, modo, dims) for f in F])
        sc = StandardScaler().fit(X[idx_tr])
        Xs = sc.transform(X)
        for C in Cs:
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
            clf.fit(Xs[idx_tr], y_bin[idx_tr])
            f1 = f1_2c(y_bin[idx_va], clf.predict(Xs[idx_va]))
            log.append({"pooling": modo, "C": C, "val_f1_esp": round(f1, 4)})
            print(f"  logreg pooling={modo:<9} C={C:<6} val F1 (Agg vs Theft) {f1:.4f}")
            if mejor is None or f1 > mejor[0] + 1e-9:
                mejor = (f1, modo, C, sc, clf)
    f1, modo, C, sc, clf = mejor
    print(f"  -> elegido pooling={modo}, C={C} (val F1 {f1:.4f})")

    def predecir(Fs):
        X = sc.transform(np.stack([pool(f, modo, dims) for f in Fs]))
        return clf.predict_proba(X)[:, 1]  # q(Theft)

    return predecir, {"pooling": modo, "C": C, "val_f1_esp": f1, "grid": log}


def esp_mil(F, y_bin, idx_tr, idx_va, seed, L, epochs, paciencia, device):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    S = np.stack([segmentar(f, L) for f in F]).astype(np.float32)  # (N, L, D)
    mu = S[idx_tr].reshape(-1, S.shape[-1]).mean(0)
    sd = S[idx_tr].reshape(-1, S.shape[-1]).std(0) + 1e-6
    S = (S - mu) / sd

    class EspMIL(nn.Module):
        def __init__(self, d_in, d=256, heads=4, drop=0.3):
            super().__init__()
            self.proj = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Dropout(drop))
            self.pos = nn.Parameter(torch.zeros(1, L, d))
            nn.init.trunc_normal_(self.pos, std=0.02)
            capa = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(capa, 1, enable_nested_tensor=False)
            self.att = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Linear(128, 1))
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(d, 2))

        def forward(self, x):
            h = self.enc(self.proj(x) + self.pos)
            w = torch.softmax(self.att(h).squeeze(-1), dim=1)
            return self.head((w.unsqueeze(-1) * h).sum(1))

    Xt = torch.tensor(S, device=device)
    yt = torch.tensor(y_bin, device=device, dtype=torch.long)
    cnt = np.bincount(y_bin[idx_tr], minlength=2).astype(np.float32)
    peso = torch.tensor(cnt.sum() / (2 * np.maximum(cnt, 1)), device=device)
    net = EspMIL(S.shape[-1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    lossf = nn.CrossEntropyLoss(weight=peso)

    def probs(idx):
        net.eval()
        with torch.no_grad():
            return torch.softmax(net(Xt[idx]).float(), 1)[:, 1].cpu().numpy()

    mejor = (-1.0, None, 0)
    sin_mejora = 0
    rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        net.train()
        orden = rng.permutation(idx_tr)
        for i in range(0, len(orden), 16):
            b = orden[i:i + 16]
            x = Xt[b]
            x = x * (torch.rand_like(x[..., :1]) > 0.1)  # apaga ~10 % de los segmentos (aumento simple)
            loss = lossf(net(x), yt[b])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        f1 = f1_2c(y_bin[idx_va], (probs(idx_va) >= 0.5).astype(int))
        if f1 > mejor[0] + 1e-9:
            mejor = (f1, {k: v.detach().clone() for k, v in net.state_dict().items()}, ep)
            sin_mejora = 0
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                break
    net.load_state_dict(mejor[1])
    print(f"  mil semilla {seed}: mejor época {mejor[2]}, val F1 (Agg vs Theft) {mejor[0]:.4f}")

    def predecir(Fs):
        Z = (np.stack([segmentar(f, L) for f in Fs]).astype(np.float32) - mu) / sd
        net.eval()
        with torch.no_grad():
            return torch.softmax(net(torch.tensor(Z, device=device)).float(), 1)[:, 1].cpu().numpy()

    return predecir, {"seed": seed, "best_epoch": mejor[2], "val_f1_esp": mejor[0]}


# ----------------------------------------------------------------------------- métricas
def metricas(y, P):
    pred = P.argmax(1)
    f1c = f1_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    anom_true, anom_pred = (y > 0).astype(int), (pred > 0).astype(int)
    m = {
        "f1_macro": f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0),
        "f1_Normal": f1c[0], "f1_Aggression": f1c[1], "f1_Theft": f1c[2],
        "f1_anomalia": f1_score(anom_true, anom_pred, zero_division=0),
        "acc": float((pred == y).mean()),
    }
    if len(set(anom_true)) == 2:
        m["auc_video"] = roc_auc_score(anom_true, 1 - P[:, 0])
    dl = y > 0  # entre los videos con delito, qué tan bien separa el tipo
    m["agg_como_theft"] = int(((y == 1) & (pred == 2)).sum())
    m["theft_como_agg"] = int(((y == 2) & (pred == 1)).sum())
    m["f1_tipo_en_delitos"] = f1_2c((y[dl] == 2).astype(int), (P[dl, 2] > P[dl, 1]).astype(int))
    return m


def leer_m0(path, videos):
    d = pd.read_csv(path).set_index("video_id")
    falta = set(videos) - set(d.index)
    assert not falta, f"{path}: faltan {len(falta)} videos del split, p. ej. {sorted(falta)[:3]}"
    d = d.loc[list(videos)]
    return d[["p_Normal", "p_Aggression", "p_Theft"]].values.astype(float), d


def combinar(P0, q_theft):
    pN = P0[:, 0]
    return np.stack([pN, (1 - pN) * (1 - q_theft), (1 - pN) * q_theft], 1)


def guardar_preds(path, d0, y, P):
    path.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({
        "video_id": d0.index, "label": [CLASES[i] for i in y], "pred": [CLASES[i] for i in P.argmax(1)],
        "p_Normal": P[:, 0].round(5), "p_Aggression": P[:, 1].round(5), "p_Theft": P[:, 2].round(5),
        "max_snippet_score": d0["max_snippet_score"].values if "max_snippet_score" in d0 else np.nan,
    })
    out.to_csv(path, index=False)


def plot_confusion(cms, titulos, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(cms), figsize=(4.6 * len(cms), 4.2))
    for ax, cm, t in zip(np.atleast_1d(axs), cms, titulos):
        ax.imshow(cm, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
        ax.set_xticks(range(3), CLASES)
        ax.set_yticks(range(3), CLASES)
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Real")
        ax.set_title(t)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--esp", choices=["logreg", "mil"], default="logreg")
    ap.add_argument("--manifest", default="data/splits/manifest_3class_v2.csv")
    ap.add_argument("--feat_dir", default="data/processed/features/convnext_s_t_diff_320")
    ap.add_argument("--keys", nargs="+", default=["rgb", "mot"])
    ap.add_argument("--m0_dir", default="artifacts/seeds/cnn_v2", help="carpeta con s1..s5 de M0")
    ap.add_argument("--out_dir", default=None, help="por defecto artifacts/seeds/cascada_<esp>_v2")
    ap.add_argument("--Cs", nargs="+", type=float, default=[0.01, 0.1, 1.0, 10.0])
    ap.add_argument("--poolings", nargs="+", default=["mean", "meanmax", "topk_mot"])
    ap.add_argument("--L", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--paciencia", type=int, default=12)
    a = ap.parse_args()

    out = Path(a.out_dir or f"artifacts/seeds/cascada_{a.esp}_v2")
    out.mkdir(parents=True, exist_ok=True)
    df = cargar_manifest(a.manifest)
    print(df.groupby(["split", "y"]).size().unstack(fill_value=0).rename(columns=dict(enumerate(CLASES))))

    fd = Path(a.feat_dir)
    F, dims = [], None
    for v in df.video_id:
        f, dims = cargar_feats(fd / f"{v}.npz", a.keys)
        F.append(f)
    print(f"Features: {len(F)} videos, dimensión por snippet {F[0].shape[1]} ({dims})")

    # el especialista solo ve videos con delito: 0 = Aggression, 1 = Theft
    delito = (df.y > 0).values
    y_bin = (df.y.values == 2).astype(int)
    idx_tr = np.where(delito & (df.split == "train").values)[0]
    idx_va = np.where(delito & (df.split == "val").values)[0]
    print(f"Especialista: train {len(idx_tr)} videos de delito ({np.bincount(y_bin[idx_tr], minlength=2)} Agg/Theft), "
          f"val {len(idx_va)} ({np.bincount(y_bin[idx_va], minlength=2)})")

    semillas = sorted(int(p.name[1:]) for p in Path(a.m0_dir).glob("s*") if p.name[1:].isdigit())
    assert semillas, f"No hay semillas en {a.m0_dir}"
    device = "cpu"
    if a.esp == "mil":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"

    especialistas, info = {}, []
    if a.esp == "logreg":
        pred_fn, inf = esp_logreg(F, dims, y_bin, idx_tr, idx_va, a.Cs, a.poolings)
        especialistas = {s: pred_fn for s in semillas}
        info.append(inf)
    else:
        for s in semillas:
            especialistas[s], inf = esp_mil(F, y_bin, idx_tr, idx_va, s, a.L, a.epochs, a.paciencia, device)
            info.append(inf)
    (out / "especialista_val.json").write_text(json.dumps(info, indent=1, default=float), encoding="utf-8")

    filas, P_m0_all, P_cas_all = [], {}, {}
    for split in ("val", "test"):
        sub = df[df.split == split]
        Fs = [F[i] for i in sub.index]
        y = sub.y.values
        for s in semillas:
            f_m0 = Path(a.m0_dir) / f"s{s}" / "reports" / split / "predictions.csv"
            if not f_m0.exists():
                if split == "test":
                    raise FileNotFoundError(f_m0)
                continue  # M0 no guardó predicciones de val: se reporta solo test
            P0, d0 = leer_m0(f_m0, sub.video_id)
            assert (d0["label"].map(CID).values == y).all(), f"{f_m0}: etiquetas distintas al manifest"
            Pc = combinar(P0, especialistas[s](Fs))
            if split == "test":
                guardar_preds(out / f"s{s}" / "reports" / "test" / "predictions.csv", d0, y, Pc)
            elif split == "val":
                guardar_preds(out / f"s{s}" / "reports" / "val" / "predictions.csv", d0, y, Pc)
            for nombre, P in (("M0", P0), ("Cascada", Pc)):
                filas.append({"modelo": nombre, "split": split, "semilla": s, **metricas(y, P)})
            P_m0_all.setdefault(split, []).append(P0)
            P_cas_all.setdefault(split, []).append(Pc)

    ps = pd.DataFrame(filas)
    ps.to_csv(out / "por_semilla.csv", index=False)
    cols = ["f1_macro", "f1_Normal", "f1_Aggression", "f1_Theft", "f1_anomalia", "f1_tipo_en_delitos", "auc_video",
            "agg_como_theft", "theft_como_agg"]
    cols = [c for c in cols if c in ps.columns]
    res = ps.groupby(["split", "modelo"])[cols].agg(["mean", "std"])
    res.columns = [f"{c}_{st}" for c, st in res.columns]
    res.round(4).to_csv(out / "resumen.csv")

    lineas = [f"# Cascada M0 + especialista ({a.esp})", ""]
    for split in ("val", "test"):
        if split not in P_m0_all:
            continue
        n_s = len(P_m0_all[split])
        print(f"\n=== {split.upper()} (media ± desv. de {n_s} semillas)")
        lineas.append(f"## {split} (media ± desviación, {n_s} semillas)\n")
        lineas.append("| Modelo | F1-macro | F1 Normal | F1 Aggression | F1 Theft | F1-anomalía | Agg→Theft | Theft→Agg |")
        lineas.append("|---|---|---|---|---|---|---|---|")
        for nombre in ("M0", "Cascada"):
            r = ps[(ps.split == split) & (ps.modelo == nombre)]
            fm = lambda c: f"{r[c].mean():.3f} ± {r[c].std(ddof=1) if len(r) > 1 else 0:.3f}"
            print(f"{nombre:<8} F1-macro {fm('f1_macro')} | Agg {fm('f1_Aggression')} | Theft {fm('f1_Theft')} | "
                  f"anomalía {fm('f1_anomalia')} | Agg→Theft {r.agg_como_theft.mean():.1f} | Theft→Agg {r.theft_como_agg.mean():.1f}")
            lineas.append(f"| {nombre} | {fm('f1_macro')} | {fm('f1_Normal')} | {fm('f1_Aggression')} | {fm('f1_Theft')} | "
                          f"{fm('f1_anomalia')} | {r.agg_como_theft.mean():.1f} | {r.theft_como_agg.mean():.1f} |")
        lineas.append("")

    # matrices de confusión y errores por subcategoría con el promedio de probabilidades de las semillas (test)
    sub = df[df.split == "test"]
    y = sub.y.values
    Pm, Pc = np.mean(P_m0_all["test"], 0), np.mean(P_cas_all["test"], 0)
    cm0 = confusion_matrix(y, Pm.argmax(1), labels=[0, 1, 2])
    cmc = confusion_matrix(y, Pc.argmax(1), labels=[0, 1, 2])
    plot_confusion([cm0, cmc], ["M0 (cnn_v2)", f"Cascada ({a.esp})"], out / "confusion_test.png")
    pd.DataFrame(cmc, index=CLASES, columns=CLASES).to_csv(out / "confusion_test_cascada.csv")
    pd.DataFrame(cm0, index=CLASES, columns=CLASES).to_csv(out / "confusion_test_m0.csv")

    err = pd.DataFrame({"video_id": sub.video_id.values, "subcategoria": [subcategoria(v) for v in sub.video_id],
                        "real": [CLASES[i] for i in y], "pred_M0": [CLASES[i] for i in Pm.argmax(1)],
                        "pred_cascada": [CLASES[i] for i in Pc.argmax(1)],
                        "p_Normal": Pm[:, 0].round(3), "q_Theft_esp": (Pc[:, 2] / np.clip(1 - Pc[:, 0], 1e-9, None)).round(3)})
    err[err.real != "Normal"].to_csv(out / "videos_delito_test.csv", index=False)
    tab = (err[err.real != "Normal"].groupby("subcategoria")
           .agg(n=("video_id", "size"),
                ok_M0=("pred_M0", lambda s: int((s == err.loc[s.index, "real"]).sum())),
                ok_cascada=("pred_cascada", lambda s: int((s == err.loc[s.index, "real"]).sum()))))
    tab.to_csv(out / "errores_subcategoria.csv")
    print("\nAciertos por subcategoría (test, promedio de semillas):")
    print(tab.to_string())

    lineas += ["## Matrices de confusión (test, promedio de probabilidades de las semillas)", "",
               "![confusion](confusion_test.png)", "", "## Aciertos por subcategoría original (test)", "",
               "| Subcategoría | n | Aciertos M0 | Aciertos cascada |", "|---|---|---|---|",
               *[f"| {i} | {r.n} | {r.ok_M0} | {r.ok_cascada} |" for i, r in tab.iterrows()], "",
               "La puntuación de anomalía es la de M0, así que el AUC/AP por video y por frame no cambian.", "",
               "Para la prueba pareada contra M0:", "",
               "```", "python baselines_mil/compare.py --ref Propuesto `",
               '  --run "Propuesto=artifacts/seeds/cnn_v2/s*/reports/test/predictions.csv" `',
               f'  --run "Cascada={out.as_posix()}/s*/reports/test/predictions.csv" `',
               f"  --out artifacts/experimentos/comparacion_cascada_{a.esp}", "```"]
    (out / "resumen.md").write_text("\n".join(lineas), encoding="utf-8")
    print(f"\nListo: {out}")


if __name__ == "__main__":
    main()
