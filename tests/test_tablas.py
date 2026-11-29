import pytest
import pandas as pd
import numpy as np

from src.modelo.parametros import cargar_escenario
from src.ag.individuo import cargar_config_ag
from src.ag.aptitud import EscalaNormalizacion
from src.ag.ag import ejecutar_ag
from src.salidas.tablas import (
    tabla_historial_generaciones,
    tabla_mejores_tres,
    evaluar_baseline_luz_continua,
    evaluar_baseline_aleatorio,
    tabla_comparativa_baselines,
    guardar_tablas,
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
        semilla=123,
        escala=escala,
    )


def test_tabla_historial_generaciones(resultado_ag_demo):
    df = tabla_historial_generaciones(resultado_ag_demo)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == len(resultado_ag_demo.historial)
    columnas_esperadas = [
        "Generacion",
        "Mejor_Aptitud",
        "Aptitud_Promedio",
        "Individuos_Factibles",
        "Min_Violacion",
        "Tamano_Frente_Pareto",
    ]
    for col in columnas_esperadas:
        assert col in df.columns
    assert not df.isnull().values.any()


def test_tabla_mejores_tres(resultado_ag_demo):
    df = tabla_mejores_tres(resultado_ag_demo)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 3

    columnas_clave = [
        "Criterio",
        "Aptitud_Producto",
        "Factible",
        "Violacion",
        "Productividad_g_L_d",
        "Energia_kWh_g",
        "Eficiencia_CO2",
        "Estres_Luminico",
        "luz_bloque_1",
        "espesor_cultivo",
        "tasa_dilucion",
        "inyeccion_co2",
        "potencia_mezclado",
    ]
    for col in columnas_clave:
        assert col in df.columns
    assert not df.isnull().values.any()


def test_evaluar_baseline_luz_continua(escenario, config_ag, resultado_ag_demo):
    base = evaluar_baseline_luz_continua(escenario, config_ag, escala=resultado_ag_demo.escala)
    assert isinstance(base, dict)
    assert "estrategia" in base
    assert len(base["genes"]) == 12
    assert len(base["objetivos"]) == 4
    assert base["aptitud_producto"] > 0
    assert np.all(np.isfinite(base["objetivos_arreglo"]))


def test_evaluar_baseline_aleatorio(escenario, config_ag, resultado_ag_demo):
    base = evaluar_baseline_aleatorio(escenario, config_ag, escala=resultado_ag_demo.escala)
    assert isinstance(base, dict)
    assert "estrategia" in base
    assert base["aptitud_producto"] > 0
    assert 0.0 <= base["fraccion_factibles"] <= 1.0


def test_tabla_comparativa_baselines(resultado_ag_demo, escenario, config_ag):
    df_comp = tabla_comparativa_baselines(resultado_ag_demo, escenario, config_ag)
    assert isinstance(df_comp, pd.DataFrame)
    # 3 individuos AG + 1 luz continua + 1 aleatorio = 5 filas
    assert len(df_comp) == 5

    cols = [
        "Estrategia",
        "Productividad_g_L_d",
        "Energia_kWh_g",
        "Eficiencia_CO2_%",
        "Estres_Luminico",
        "Aptitud_Producto",
        "Violacion",
        "Factible",
    ]
    for c in cols:
        assert c in df_comp.columns
    assert not df_comp.isnull().values.any()


def test_guardar_tablas(resultado_ag_demo, escenario, config_ag, tmp_path):
    rutas = guardar_tablas(resultado_ag_demo, escenario, directorio=tmp_path, config_ag=config_ag)
    assert len(rutas) == 6
    for nombre, ruta in rutas.items():
        assert ruta.exists()
        assert ruta.stat().st_size > 0
