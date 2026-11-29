import pytest
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from src.modelo.parametros import cargar_escenario
from src.ag.individuo import cargar_config_ag
from src.ag.aptitud import EscalaNormalizacion
from src.ag.ag import ejecutar_ag
from src.salidas.graficas import (
    graficar_evolucion_aptitud,
    graficar_frente_pareto_2d,
    graficar_perfil_luz,
    graficar_series_temporales,
    guardar_todas_las_graficas,
)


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


def test_graficar_evolucion_aptitud(resultado_ag_demo, tmp_path):
    ruta = tmp_path / "evolucion.png"
    fig = graficar_evolucion_aptitud(resultado_ag_demo, ruta)
    assert isinstance(fig, plt.Figure)
    assert ruta.exists()
    assert ruta.stat().st_size > 0
    plt.close(fig)


def test_graficar_frente_pareto_2d(resultado_ag_demo, tmp_path):
    ruta = tmp_path / "pareto_2d.png"
    fig = graficar_frente_pareto_2d(resultado_ag_demo, ruta)
    assert isinstance(fig, plt.Figure)
    assert ruta.exists()
    assert ruta.stat().st_size > 0
    plt.close(fig)


def test_graficar_perfil_luz(resultado_ag_demo, tmp_path):
    ruta = tmp_path / "perfil_luz.png"
    fig = graficar_perfil_luz(resultado_ag_demo, ruta)
    assert isinstance(fig, plt.Figure)
    assert ruta.exists()
    assert ruta.stat().st_size > 0
    plt.close(fig)


def test_graficar_series_temporales(escenario, resultado_ag_demo, tmp_path):
    ruta = tmp_path / "series.png"
    genes = resultado_ag_demo.mejores_tres[0]["genes_arreglo"]
    fig = graficar_series_temporales(genes, escenario, ruta)
    assert isinstance(fig, plt.Figure)
    assert ruta.exists()
    assert ruta.stat().st_size > 0
    plt.close(fig)


def test_guardar_todas_las_graficas(escenario, resultado_ag_demo, tmp_path):
    rutas = guardar_todas_las_graficas(resultado_ag_demo, escenario, directorio=tmp_path)
    assert len(rutas) == 4
    for k, p in rutas.items():
        assert p.exists()
        assert p.stat().st_size > 0
