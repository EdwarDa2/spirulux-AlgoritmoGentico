"""Pruebas de transferencia de gases: fisica, unidades y casos de borde."""
import numpy as np
import pytest

from src.modelo.parametros import cargar_escenario, valor
from src.modelo.transferencia import (
    R_GAS_L,
    caudal_co2_superficial,
    coeficiente_henry_adimensional,
    co2_inyectado_moles,
    energia_mezclado_kwh,
    flujo_co2,
    fraccion_co2_entrada,
    kla_co2,
    kla_oxigeno,
    unidades_transferencia,
    velocidad_superficial_gas,
)


@pytest.fixture
def esc():
    return cargar_escenario("escenario_base")


def test_velocidad_superficial_con_33_w_m3(esc):
    # F11: P/V = 29.4 a 49.1 W/m3 da U_G del orden de 3 a 5 mm/s
    u = velocidad_superficial_gas(33.0, 0.0, esc)
    assert u == pytest.approx(0.8 * 33.0 / (1000.0 * 9.81), rel=1e-9)
    assert 0.002 < u < 0.003


def test_velocidad_superficial_crece_con_potencia_y_co2(esc):
    base = velocidad_superficial_gas(30.0, 0.0, esc)
    assert velocidad_superficial_gas(60.0, 0.0, esc) > base
    assert velocidad_superficial_gas(30.0, 2.0, esc) > base


def test_caudal_de_co2_en_unidades_de_velocidad():
    # 1 mL min-1 L-1 = (1e-6 m3 / 60 s) / 1e-3 m3 = 1.667e-5 m/s
    assert caudal_co2_superficial(1.0) == pytest.approx(1.0 / 60000.0, rel=1e-12)


def test_kla_crece_hasta_saturarse_y_co2_es_el_91_por_ciento(esc):
    u_sat = valor(esc, "gases", "u_sat")
    kla_bajo = kla_oxigeno(u_sat / 2.0, esc)
    kla_alto = kla_oxigeno(u_sat * 3.0, esc)
    assert kla_bajo == pytest.approx(valor(esc, "gases", "kla_max") / 2.0)
    assert kla_alto == pytest.approx(valor(esc, "gases", "kla_max"))
    assert kla_co2(u_sat, esc) == pytest.approx(0.91 * valor(esc, "gases", "kla_max"))


def test_coeficiente_de_henry_adimensional(esc):
    # Hcp * R * T: 3.3e-7 mol L-1 Pa-1 * 8314 Pa L mol-1 K-1
    assert coeficiente_henry_adimensional(35.0, esc) == pytest.approx(0.845, rel=0.01)
    assert coeficiente_henry_adimensional(25.0, esc) < coeficiente_henry_adimensional(35.0, esc)


def test_unidades_de_transferencia_en_la_saturacion(esc):
    u = valor(esc, "gases", "u_sat")
    kla = kla_co2(u, esc)
    ntu = unidades_transferencia(u, kla, 0.5, 35.0, esc)
    # kla(CO2) = 0.91 * 0.0087 = 0.007917 s-1 -> NTU = 0.797, removal = 0.549
    assert ntu == pytest.approx(0.797, rel=0.02)
    assert -np.expm1(-ntu) == pytest.approx(0.549, rel=0.02)


def test_sin_gas_no_hay_transferencia_ni_unidades(esc):
    u = velocidad_superficial_gas(0.0, 0.0, esc)
    assert unidades_transferencia(u, kla_co2(u, esc), 0.5, 35.0, esc) == 0.0
    assert flujo_co2(0.27, 10.4, u, 0.0, 0.5, 35.0, esc) == 0.0


def test_inyectar_co2_aumenta_la_fraccion_de_entrada(esc):
    u = velocidad_superficial_gas(80.0, 0.0, esc)
    y_aire = fraccion_co2_entrada(0.0, u, esc)
    y_in = fraccion_co2_entrada(2.0, velocidad_superficial_gas(80.0, 2.0, esc), esc)
    assert y_aire == pytest.approx(0.0004)
    assert 0.004 < y_in < 0.008


def test_con_co2_puro_el_flujo_al_liquido_es_positivo(esc):
    u = velocidad_superficial_gas(80.0, 2.0, esc)
    flujo = flujo_co2(0.27, 10.4, u, 2.0, 0.5, 35.0, esc)
    assert flujo > 0.0
    assert flujo < 0.01


def test_con_solo_aire_el_medio_alcalino_pierde_co2(esc):
    # DIC alto y pH 9: el CO2 de equilibrio supera al del aire (F10)
    u = velocidad_superficial_gas(80.0, 0.0, esc)
    assert flujo_co2(0.5, 9.0, u, 0.0, 0.5, 35.0, esc) < 0.0


def test_el_flujo_crece_con_la_inyeccion_y_baja_al_diluirla_con_mas_aire(esc):
    f1 = flujo_co2(0.27, 10.4, velocidad_superficial_gas(20.0, 1.0, esc),
                   1.0, 0.5, 35.0, esc)
    f2 = flujo_co2(0.27, 10.4, velocidad_superficial_gas(20.0, 2.0, esc),
                   2.0, 0.5, 35.0, esc)
    f3 = flujo_co2(0.27, 10.4, velocidad_superficial_gas(80.0, 2.0, esc),
                   2.0, 0.5, 35.0, esc)
    assert f1 < f2
    # Con la misma inyeccion, mas aire baja la fraccion de CO2 del gas: se
    # absorbe menos carbono por mol inyectado (pero se agita mejor).
    assert f3 < f2


def test_no_se_puede_absorber_mas_co2_del_inyectado(esc):
    inyeccion, horas = 2.0, 1.0
    u = velocidad_superficial_gas(80.0, inyeccion, esc)
    transferido = flujo_co2(0.27, 10.4, u, inyeccion, 0.5, 35.0, esc) * horas
    inyectado = co2_inyectado_moles(inyeccion, horas, 35.0, esc)
    assert transferido == pytest.approx(inyectado, rel=0.35)
    assert transferido <= inyectado * 1.05   # el aire aporta una fraccion minima


def test_energia_del_soplador_es_por_volumen_y_tiempo(esc):
    # 50 W/m3 * 4 L / 1000 L/m3 * 2 h / 1000 W/kW = 0.0004 kWh
    assert energia_mezclado_kwh(50.0, 4.0, 2.0) == pytest.approx(0.0004)
    assert energia_mezclado_kwh(50.0, 8.0, 2.0) == pytest.approx(
        2.0 * energia_mezclado_kwh(50.0, 4.0, 2.0))


def test_moles_de_co2_inyectado_por_hora(esc):
    volumen_molar = R_GAS_L * (35.0 + 273.15) / valor(esc, "gases", "presion_atm_pa")
    esperado = 60.0 / (volumen_molar * 1000.0)   # 1 mL = 1e-3 L
    assert co2_inyectado_moles(1.0, 1.0, 35.0, esc) == pytest.approx(esperado, rel=1e-9)


def test_todo_es_vectorizado_y_determinista(esc):
    potencias = np.array([0.0, 30.0, 80.0])
    ws = velocidad_superficial_gas(potencias, 1.0, esc)
    flujos = flujo_co2(np.full(3, 0.27), np.full(3, 10.4), ws, 1.0, 0.5, 35.0, esc)
    assert flujos.shape == (3,)
    for i in range(3):
        solo = flujo_co2(0.27, 10.4, ws[i], 1.0, 0.5, 35.0, esc)
        assert flujos[i] == pytest.approx(solo)
    assert np.array_equal(flujos, flujo_co2(np.full(3, 0.27), np.full(3, 10.4),
                                            ws, 1.0, 0.5, 35.0, esc))


@pytest.mark.parametrize("funcion,argumentos", [
    (caudal_co2_superficial, {"inyeccion_ml_min_L": -1.0}),
    (kla_oxigeno, {"u_g": -1.0}),
    (energia_mezclado_kwh, {"potencia_w_m3": 1.0, "volumen_L": -1.0, "horas": 1.0}),
    (energia_mezclado_kwh, {"potencia_w_m3": 1.0, "volumen_L": 1.0, "horas": -1.0}),
])
def test_entradas_negativas_se_rechazan(esc, funcion, argumentos):
    if funcion is kla_oxigeno:
        argumentos["escenario"] = esc
    with pytest.raises(ValueError, match="negativo"):
        funcion(**argumentos)


def test_dic_negativo_se_rechaza(esc):
    with pytest.raises(ValueError, match="dic"):
        flujo_co2(-0.1, 10.4, 0.005, 1.0, 0.5, 35.0, esc)
