import contextlib
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

from main import FORMULA_APTITUD, main


RAIZ_PROYECTO = Path(__file__).resolve().parents[1]


def test_main_modo_demo_ejecuta_correctamente(tmp_path, capsys):
    t_inicio = time.perf_counter()
    codigo_salida = main(["--modo", "demo", "--dir-salida", str(tmp_path), "--semilla", "42"])
    duracion = time.perf_counter() - t_inicio

    # El modo demo termina siempre; el código de salida refleja el tiempo total.
    assert duracion > 0
    assert codigo_salida in (0, 1)
    assert codigo_salida == (0 if duracion < 30.0 else 1)

    salida = capsys.readouterr().out
    assert "Modo seleccionado : DEMO" in salida
    assert "RESUMEN DE RESULTADOS" in salida
    assert "Tiempo total transcurrido:" in salida
    assert FORMULA_APTITUD in salida
    assert "profesor" not in salida.lower()
    assert "Regla" not in salida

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

    # Verificar video MP4 (sin sustitución silenciosa por GIF)
    assert (tmp_path / "video_resumen_optimizacion.mp4").exists()
    assert not (tmp_path / "video_resumen_optimizacion.gif").exists()


def test_main_sin_video(tmp_path):
    codigo_salida = main(["--modo", "demo", "--sin-video", "--dir-salida", str(tmp_path)])
    assert codigo_salida in (0, 1)

    assert (tmp_path / "tabla_historial_generaciones.csv").exists()
    assert (tmp_path / "graficas" / "evolucion_aptitud.png").exists()
    assert not (tmp_path / "video_resumen_optimizacion.mp4").exists()
    assert not (tmp_path / "video_resumen_optimizacion.gif").exists()


def test_main_cli_subprocess(tmp_path):
    # Probar ejecución real desde terminal como proceso independiente.
    cmd = [
        sys.executable,
        "main.py",
        "--modo", "demo",
        "--sin-video",
        "--dir-salida", str(tmp_path),
        "--semilla", "42",
    ]
    # Margen amplio: en equipos lentos el modo demo puede tardar cerca de un minuto.
    res = subprocess.run(
        cmd,
        cwd=RAIZ_PROYECTO,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode in (0, 1)
    assert "Modo seleccionado : DEMO" in res.stdout
    assert "RESUMEN DE RESULTADOS" in res.stdout
    assert "Tiempo total transcurrido:" in res.stdout
    assert FORMULA_APTITUD in res.stdout
    if res.returncode == 0:
        assert "Modo rápido completado en MENOS de 30 segundos" in res.stdout
    else:
        assert "El modo rápido superó los 30 segundos" in res.stdout
    assert (tmp_path / "tabla_comparativa_baselines.csv").exists()


def test_main_estado_salida_refleja_el_tiempo_total(tmp_path, capsys):
    resultado = MagicMock()
    resultado.frente_pareto_genes = []
    resultado.mejores_tres = []

    parches = [
        patch("main.cargar_escenario", return_value={}),
        patch("main.cargar_config_ag", return_value={"semilla": 42}),
        patch("main.ejecutar_ag", return_value=resultado),
        patch("main.guardar_tablas", return_value={}),
        patch("main.guardar_todas_las_graficas", return_value={}),
        patch("main.generar_video_resumen", return_value=Path("video.mp4")),
        patch("main.tabla_comparativa_baselines", return_value=MagicMock()),
        patch("main.dataframe_a_markdown", return_value="tabla"),
        # Cuatro lecturas del reloj: inicio, inicio AG, fin AG y fin del proceso.
        patch("main.time.perf_counter", side_effect=[100.0, 101.0, 102.0, 131.0,
                                                     200.0, 201.0, 202.0, 210.0]),
    ]
    with contextlib.ExitStack() as pila:
        for parche in parches:
            pila.enter_context(parche)
        codigo_demo = main(["--modo", "demo", "--sin-video", "--dir-salida", str(tmp_path)])
        salida_demo = capsys.readouterr().out
        codigo_completo = main(["--modo", "completo", "--sin-video", "--dir-salida", str(tmp_path)])
        salida_completa = capsys.readouterr().out

    assert codigo_demo == 1
    assert "Tiempo total transcurrido: 31.00 segundos" in salida_demo
    assert "El modo rápido superó los 30 segundos" in salida_demo
    assert "MENOS de 30 segundos" not in salida_demo

    assert codigo_completo == 0
    assert "Tiempo total transcurrido: 10.00 segundos" in salida_completa
    assert "30 segundos" not in salida_completa
