"""
Ablación de flujos (Sprint 4): prepara las dos variantes de un solo flujo del modelo propuesto.

Para cada variante copia las features de M0 (features.dir de la config base) y pone en ceros el flujo
que se quita. Un flujo que siempre recibe ceros no aporta información, así que la arquitectura, los
hiperparámetros y el entrenamiento son idénticos a los del modelo de dos flujos; solo cambia la entrada.

    solo_rgb_v2 : apariencia (ConvNeXt-S sobre RGB); el array "mot" queda en ceros
    solo_mot_v2 : movimiento (ConvNeXt-T sobre |Δframe|); el array "rgb" queda en ceros

También escribe configs/hr320_solo_rgb_v2.yaml y configs/hr320_solo_mot_v2.yaml (copias de la base con
otra carpeta de features, checkpoints y reports). Es reanudable: salta los .npz que ya existen.

    python baselines_mil/ablacion_flujos_prep.py
"""
import argparse
import re
from pathlib import Path

import numpy as np

VARIANTES = {"solo_rgb_v2": "mot", "solo_mot_v2": "rgb"}   # run -> flujo que se pone en ceros


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_config", default="configs/hr320_cnn_v2.yaml")
    ap.add_argument("--runs", nargs="+", default=list(VARIANTES))
    a = ap.parse_args()

    base = Path(a.base_config)
    txt = base.read_text(encoding="utf-8")
    m = re.search(r"^features:.*\n(?:\s+#.*\n)*\s+dir:\s*(\S+)", txt, re.M)
    assert m, f"No encuentro features.dir en {base}"
    src = Path(m.group(1))
    files = sorted(src.glob("*.npz"))
    assert files, f"No hay .npz en {src}"
    print(f"Base: {base} | features: {src} ({len(files)} videos)")

    for run in a.runs:
        apagar = VARIANTES[run]
        dst = Path(f"{src}_{run.replace('_v2', '')}")
        dst.mkdir(parents=True, exist_ok=True)
        hechos = 0
        for f in files:
            out = dst / f.name
            if out.exists():
                continue
            z = np.load(f, allow_pickle=True)
            arrs = {k: z[k] for k in z.files}
            assert apagar in arrs, f"{f.name} no tiene el array '{apagar}' (tiene {list(arrs)})"
            arrs[apagar] = np.zeros_like(arrs[apagar])
            np.savez_compressed(out, **arrs)
            hechos += 1
        print(f"[{run}] {dst}: {hechos} nuevos, {len(list(dst.glob('*.npz')))} en total ('{apagar}' en ceros)")

        # index.json y demás archivos de la carpeta (vad los necesita); si citan la carpeta original, se cambia
        for f in sorted(p for p in src.iterdir() if p.is_file() and p.suffix != ".npz"):
            try:
                t = f.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                (dst / f.name).write_bytes(f.read_bytes())
                print(f"[{run}] copiado (binario): {f.name}")
                continue
            n = 0
            variantes = {src.as_posix(): dst.as_posix(), str(src): str(dst),
                         str(src).replace("\\", "\\\\"): str(dst).replace("\\", "\\\\")}
            for viejo, nuevo in variantes.items():
                # solo la ruta exacta (no seguida de letra, número o _): la nueva ruta empieza igual que la vieja
                t, k = re.subn(re.escape(viejo) + r"(?![\w])", lambda _m, s=nuevo: s, t)
                n += k
            (dst / f.name).write_text(t, encoding="utf-8")
            print(f"[{run}] copiado: {f.name}" + (f" ({n} rutas apuntaban a la carpeta original, cambiadas)" if n else ""))

        cfg = txt
        cfg = cfg.replace(m.group(0), m.group(0).replace(m.group(1), dst.as_posix()))
        cfg = re.sub(r"(checkpoints_dir:\s*)\S+", rf"\g<1>artifacts/checkpoints_320_{run}", cfg, count=1)
        cfg = re.sub(r"(reports_dir:\s*)\S+", rf"\g<1>artifacts/reports_320_{run}", cfg, count=1)
        quitado = "movimiento" if apagar == "mot" else "apariencia"
        cfg = (f"# ABLACIÓN DE FLUJOS ({run}): igual que {base.name}, pero con el flujo de {quitado} en ceros.\n"
               f"# Generado por baselines_mil/ablacion_flujos_prep.py. No correr `vad extract` con esta config.\n") + cfg
        out_cfg = base.parent / f"hr320_{run}.yaml"
        out_cfg.write_text(cfg, encoding="utf-8")
        print(f"[{run}] config: {out_cfg}")


if __name__ == "__main__":
    main()
