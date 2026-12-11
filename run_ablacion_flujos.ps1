# -----------------------------------------------------------------------------
# Sprint 4 - Ablacion de flujos del modelo propuesto (5 semillas por variante).
#   solo_rgb_v2 : solo apariencia (movimiento en ceros)
#   solo_mot_v2 : solo movimiento (apariencia en ceros)
# Por cada variante: primera etapa (vad train / evaluate / localize) y cascada con
# especialista MIL del mismo flujo. Al final, compare.py contra el modelo propuesto.
#
# Uso (desde la raiz de MIA, con el entorno `anomalia` activado):
#     .\run_ablacion_flujos.ps1
#     .\run_ablacion_flujos.ps1 -Runs solo_mot_v2 -Seeds 1,2     # solo una parte
# Es reanudable: salta las semillas que ya tienen sus reportes.
# -----------------------------------------------------------------------------
param(
    [string[]]$Runs = @("solo_rgb_v2", "solo_mot_v2"),
    [int[]]$Seeds = @(1, 2, 3, 4, 5)
)
$ErrorActionPreference = "Stop"
$Keys = @{ "solo_rgb_v2" = "rgb"; "solo_mot_v2" = "mot" }

# 1. Copias de las features con un flujo en ceros + configs
python baselines_mil/ablacion_flujos_prep.py --runs $Runs
if ($LASTEXITCODE -ne 0) { throw "ablacion_flujos_prep fallo" }

foreach ($run in $Runs) {
    $cfg = "configs/hr320_$run.yaml"
    Write-Host "`n==================== $run  ($cfg) ====================" -ForegroundColor Cyan

    # 2. Primera etapa: mismo entrenamiento que cnn_v2, 5 semillas
    foreach ($s in $Seeds) {
        $ck = "artifacts/seeds/$run/s$s"
        Write-Host "--- $run - semilla $s ---" -ForegroundColor Yellow
        if (-not (Test-Path "$ck/reports/test/predictions.csv")) {
            vad --config $cfg train --set train.seed=$s --set paths.checkpoints_dir=$ck
            if ($LASTEXITCODE -ne 0) { throw "train fallo en $run s$s" }
            vad --config $cfg evaluate --set paths.checkpoints_dir=$ck --set paths.reports_dir=$ck/reports
            if ($LASTEXITCODE -ne 0) { throw "evaluate fallo en $run s$s" }
        } else { Write-Host "ya evaluado, se salta train/evaluate" }
        if (-not (Test-Path "$ck/reports/localization_test/summary.csv")) {
            vad --config $cfg localize --set paths.checkpoints_dir=$ck --set paths.reports_dir=$ck/reports
            if ($LASTEXITCODE -ne 0) { throw "localize fallo en $run s$s" }
        } else { Write-Host "ya localizado, se salta localize" }
    }

    # 3. Segunda etapa: especialista MIL con el mismo flujo (features originales, solo esa clave)
    $k = $Keys[$run]
    python baselines_mil/cascada.py --esp mil --keys $k `
        --m0_dir "artifacts/seeds/$run" --out_dir "artifacts/seeds/cascada_mil_$run"
    if ($LASTEXITCODE -ne 0) { throw "cascada fallo en $run" }
}

# 4. Prueba pareada contra el modelo propuesto (cascada de dos flujos)
$cmpArgs = @("--ref", "Propuesto", "--run", "Propuesto=artifacts/seeds/cascada_mil_v2/s*/reports/test/predictions.csv")
$Nombres = @{ "solo_rgb_v2" = "Solo-apariencia"; "solo_mot_v2" = "Solo-movimiento" }
foreach ($run in @("solo_rgb_v2", "solo_mot_v2")) {
    if (Test-Path "artifacts/seeds/cascada_mil_$run/s1/reports/test/predictions.csv") {
        $cmpArgs += @("--run", "$($Nombres[$run])=artifacts/seeds/cascada_mil_$run/s*/reports/test/predictions.csv")
    }
}
$cmpArgs += @("--out", "artifacts/experimentos/ablacion_flujos")
python baselines_mil/compare.py @cmpArgs
if ($LASTEXITCODE -ne 0) { throw "compare fallo" }

Write-Host "`nListo. Abre notebooks/08_ablacion_flujos.ipynb y Run All." -ForegroundColor Green
