"""Pruebas del análisis de sensibilidad de los parámetros provisionales."""
import numpy as np
import pytest

from src.modelo import sensibilidad as sens
from src.modelo.parametros import cargar_escenario, valor
from src.modelo.simulador import ConfigSimulacion, simular


@pytest.fixture
def esc():
    return cargar_escenario("escenario_base")


@pytest.fixture
def genes():
    # Plan con inyección y mezclado: los parámetros de gases tienen efecto.
    return np.array([135.0] * 8 + [4.0, 24 / 62.5, 1.0, 80.0])


def test_los_factores_de_kla_cubren_el_rango_publicado(esc):
    kla = valor(esc, "gases", "kla_max")
    assert sens.KLA_BASE == pytest.approx(kla)
    assert 0.0018 <= kla * min(sens.FACTORES_KLA) <= 0.0020
    assert 0.0750 <= kla * max(sens.FACTORES_KLA) <= 0.0760


def test_no_modifica_el_escenario_original(esc):
    original = valor(esc, "gases", "kla_max")
    copia = sens.escenario_con_valor(esc, "gases", "kla_max", original * 2.0)
    assert valor(esc, "gases", "kla_max") == original
    assert valor(copia, "gases", "kla_max") == original * 2.0


def test_kla_mueve_el_pH_pero_casi_no_los_objetivos(esc, genes):
    filas = sens.sensibilidad_parametro(
        genes, esc, ConfigSimulacion(), "gases", "kla_max",
        [sens.KLA_BASE * f for f in (0.2, 8.7)],
        campos=("productividad_biomasa", "ph_final"))
    prod = [f for f in filas if f["campo"] == "productividad_biomasa"]
    ph = [f for f in filas if f["campo"] == "ph_final"]
    assert max(abs(f["cambio_rel"]) for f in prod) < 0.01
    assert max(abs(f["cambio_abs"]) for f in ph) > 0.3


def test_la_fraccion_de_carbono_escala_la_eficiencia(esc, genes):
    filas = sens.sensibilidad_parametro(
        genes, esc, ConfigSimulacion(), "carbono", "fraccion_carbono_biomasa_seca",
        [sens.FRACCION_C_SECA, sens.FRACCION_C_ALT],
        campos=("eficiencia_co2", "productividad_biomasa"))
    ef = [f for f in filas if f["campo"] == "eficiencia_co2"]
    assert ef[1]["resultado"] / ef[0]["resultado"] == pytest.approx(
        sens.FRACCION_C_ALT / sens.FRACCION_C_SECA, rel=0.01)
    prod = [f for f in filas if f["campo"] == "productividad_biomasa"]
    assert all(abs(f["cambio_rel"]) < 1e-3 for f in prod)


def test_el_acople_optico_escala_la_energia_del_LED(esc, genes):
    base = simular(genes, esc)
    x = sens.escenario_con_valor(esc, "energia", "acople_optico", 0.3)
    r = simular(genes, x)
    assert r.energia_led_kwh[0] / base.energia_led_kwh[0] == pytest.approx(1.0 / 0.3)
    assert r.energia_por_gramo[0] > base.energia_por_gramo[0]
    assert r.productividad_biomasa[0] == pytest.approx(base.productividad_biomasa[0])


def test_la_temperatura_afecta_y_el_area_se_cancela(esc, genes):
    frio = simular(genes, esc, ConfigSimulacion(T_C=25.0))
    base = simular(genes, esc)
    assert frio.productividad_biomasa[0] < base.productividad_biomasa[0] * 0.7
    grande = simular(genes, esc, ConfigSimulacion(area_m2=1.0))
    assert grande.energia_por_gramo[0] == pytest.approx(base.energia_por_gramo[0])


def test_la_tabla_completa_tiene_la_forma_y_el_resumen_es_determinista(esc, genes):
    filas = sens.tabla_sensibilidad(genes, esc)
    assert len(filas) == 6 * (4 + 2 + 3 + 2 + 8)
    assert all(np.isfinite(f["base"]) and np.isfinite(f["resultado"]) for f in filas)
    assert all(f["campo"] in sens.CAMPOS for f in filas)
    resumen = sens.resumen(filas)
    assert ("gases.kla_max", "ph_final") in resumen
    assert sens.resumen(filas) == resumen


def test_parametro_o_campo_inexistente_se_rechaza(esc, genes):
    with pytest.raises(ValueError, match="no existe"):
        sens.escenario_con_valor(esc, "gases", "inexistente", 1.0)
    with pytest.raises(ValueError, match="ConfigSimulacion"):
        sens.sensibilidad_config(genes, esc, ConfigSimulacion(), "inexistente", [1.0])
    with pytest.raises(ValueError, match="no existe"):
        sens.sensibilidad_parametro(genes, esc, ConfigSimulacion(),
                                    "gases", "inexistente", [1.0])
