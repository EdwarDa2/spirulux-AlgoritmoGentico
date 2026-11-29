import time
import subprocess
import sys
import pytest
from pathlib import Path

from main import main


def test_main_modo_demo_ejecuta_correctamente_y_rapido(tmp_path):
    t_inicio = time.perf_counter()
    codigo_salida = main(["--modo", "demo", "--dir-salida", str(tmp_path), "--semilla", "42"])
    t_fin = time.perf_counter()
    duracion = t_fin - t_inicio

    assert codigo_salida == 0
    assert duracion < 30.0  # R5: Menos de 30 segundos en modo demo

    # Verificar existencia de tablas
    assert (tmp_path / "tabla_historial_generaciones.csv").exists()
    assert (tmp_path / "tabla_historial_generaciones.md").exists()
    assert (tmp_path / "tabla_mejores_tres.csv").exists()
    assert (tmp_path / "tabla_mejores_tres.md").exists()
    assert (tmp_path / "tabla_comparativa_baselines.csv").exists()
    assert (tmp_path / "tabla_comparativa_baselines.md").exists()

    # Verificar existencia de gráficas
    dir_graficas = tmp_path / "graficas"
    assert (dir_graficas / "evolucion_aptitud.png").exists()
    assert (dir_graficas / "frente_pareto_2d.png").exists()
    assert (dir_graficas / "perfil_luz_optimizado.png").exists()
    assert (dir_graficas / "series_temporales_mejor.png").exists()

    # Verificar video (mp4 o gif fallback)
    video_mp4 = tmp_path / "video_resumen_optimizacion.mp4"
    video_gif = tmp_path / "video_resumen_optimizacion.gif"
    assert video_mp4.exists() or video_gif.exists()


def test_main_sin_video(tmp_path):
    codigo_salida = main(["--modo", "demo", "--sin-video", "--dir-salida", str(tmp_path)])
    assert codigo_salida == 0

    assert (tmp_path / "tabla_historial_generaciones.csv").exists()
    assert (tmp_path / "graficas" / "evolucion_aptitud.png").exists()
    assert not (tmp_path / "video_resumen_optimizacion.mp4").exists()


def test_main_cli_subprocess(tmp_path):
    # Probar ejecución real desde terminal como proceso independiente
    cmd = [
        sys.executable,
        "main.py",
        "--modo", "demo",
        "--sin-video",
        "--dir-salida", str(tmp_path),
        "--semilla", "42",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    assert res.returncode == 0
    assert "CUMPLE REGLA R5" in res.stdout
    assert (tmp_path / "tabla_comparativa_baselines.csv").exists()
