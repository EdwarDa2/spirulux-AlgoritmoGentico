import pytest
from pathlib import Path
from unittest.mock import patch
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


def test_generar_video_resumen_crea_mp4_valido(resultado_ag_demo, tmp_path):
    ruta_vid = tmp_path / "resumen.mp4"
    ruta_generada = generar_video_resumen(resultado_ag_demo, ruta_salida=ruta_vid, fps=4)

    assert ruta_generada == ruta_vid
    assert ruta_generada.suffix == ".mp4"
    assert ruta_generada.exists()

    datos = ruta_generada.read_bytes()
    assert len(datos) > 1000
    assert datos[4:8] == b"ftyp"          # cabecera de contenedor MP4
    assert not datos.startswith(b"GIF8")  # no se sustituyó por un GIF

    # No se crea un fichero GIF alternativo de forma silenciosa.
    assert not (tmp_path / "resumen.gif").exists()


def test_generar_video_resumen_falla_y_limpia_archivo_parcial(resultado_ag_demo, tmp_path):
    ruta_vid = tmp_path / "resumen.mp4"

    def escribir_parcial_y_fallar(ruta, frames, fps):
        with open(ruta, "wb") as f:
            f.write(b"contenido incompleto")
        raise OSError("codificación interrumpida")

    with patch("imageio.v2.mimsave", side_effect=escribir_parcial_y_fallar):
        with pytest.raises(RuntimeError, match="No se pudo generar el video"):
            generar_video_resumen(resultado_ag_demo, ruta_salida=ruta_vid, fps=4)

    assert not ruta_vid.exists()
    assert not (tmp_path / "resumen.gif").exists()


def test_generar_video_resumen_rechaza_gif_escrito_como_mp4(resultado_ag_demo, tmp_path):
    ruta_vid = tmp_path / "resumen.mp4"

    def escribir_gif(ruta, frames, fps):
        with open(ruta, "wb") as f:
            f.write(b"GIF89a" + b"0" * 2000)

    with patch("imageio.v2.mimsave", side_effect=escribir_gif):
        with pytest.raises(RuntimeError, match="no es un MP4 válido"):
            generar_video_resumen(resultado_ag_demo, ruta_salida=ruta_vid, fps=4)

    assert not ruta_vid.exists()
    assert not (tmp_path / "resumen.gif").exists()


def test_generar_video_resumen_rechaza_salida_vacia(resultado_ag_demo, tmp_path):
    ruta_vid = tmp_path / "resumen.mp4"

    # mimsave no crea el archivo: se informa en lugar de devolver una ruta falsa.
    with patch("imageio.v2.mimsave", return_value=None):
        with pytest.raises(RuntimeError, match="No se pudo generar el video"):
            generar_video_resumen(resultado_ag_demo, ruta_salida=ruta_vid, fps=4)

    assert not ruta_vid.exists()
