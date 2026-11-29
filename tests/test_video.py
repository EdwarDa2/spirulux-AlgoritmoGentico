import pytest
from pathlib import Path
import numpy as np

from src.modelo.parametros import cargar_escenario
from src.ag.individuo import cargar_config_ag
from src.ag.aptitud import EscalaNormalizacion
from src.ag.ag import ejecutar_ag
from src.salidas.video import generar_video_resumen


@pytest.fixture
def escenario():
    return cargar_escenario()


@pytest.fixture
def config_ag():
    return cargar_config_ag()


@pytest.fixture
def resultado_ag_demo(escenario, config_ag):
    escala = EscalaNormalizacion(
        minimos=np.array([0.05, 0.05, 0.10, 0.0]),
        maximos=np.array([0.40, 1.50, 0.95, 200.0]),
    )
    return ejecutar_ag(
        escenario=escenario,
        config_ag=config_ag,
        modo="demo",
        semilla=42,
        escala=escala,
    )


def test_generar_video_resumen(resultado_ag_demo, tmp_path):
    ruta_vid = tmp_path / "resumen.mp4"
    ruta_generada = generar_video_resumen(resultado_ag_demo, ruta_salida=ruta_vid, fps=4)
    assert ruta_generada.exists()
    assert ruta_generada.stat().st_size > 1000  # archivo de video no vacío
