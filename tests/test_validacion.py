"""Validación del modelo contra datos publicados (config/referencia.json)."""
import numpy as np
import pytest

from src.modelo.crecimiento import tasa_crecimiento
from src.modelo.parametros import cargar_escenario, cargar_json
from src.modelo.simulador import ConfigSimulacion, simular


def _biomasa_estacionaria(q, L_cm, T_C, D_h, esc):
    """Resuelve r(X) = D*X por bisección (quimiostato en estado estacionario)."""
    lo, hi = 0.01, 5.0
    for _ in range(80):
        medio = (lo + hi) / 2
        if tasa_crecimiento(q, medio, L_cm, T_C, esc) - D_h * medio > 0:
            lo = medio
        else:
            hi = medio
    return (lo + hi) / 2


def test_reproduce_el_caso_continuo_de_farges_2009():
    esc = cargar_escenario("escenario_base")
    ref = cargar_json("referencia")["farges_2009_continuo"]
    D = 1.0 / ref["tiempo_residencia"]["valor"]
    X = _biomasa_estacionaria(ref["q_incidente"]["valor"], ref["espesor"]["valor"] * 100.0,
                              ref["temperatura"]["valor"], D, esc)
    productividad = float(tasa_crecimiento(ref["q_incidente"]["valor"], X,
                                           ref["espesor"]["valor"] * 100.0,
                                           ref["temperatura"]["valor"], esc))
    # Tolerancia de 20 %: el modelo usa una atenuación exponencial simple, no la solución
    # de dos flujos del artículo. Hoy queda unos 15 % por debajo (conservador).
    assert X == pytest.approx(ref["biomasa_salida"]["valor"], rel=0.20)
    assert productividad == pytest.approx(ref["productividad"]["valor"], rel=0.20)


def test_el_caso_de_kishi_sigue_pendiente_de_validacion():
    """Guarda de honestidad (C8/C9): no presentar Kishi como validado.

    El simulador es un panel plano con atenuación exponencial; el caso de F10 es
    un cilindro de 10.6 cm con otro régimen de mezclado. Con la configuración
    publicada el modelo queda cerca de la mitad del dato medido. Se documenta
    la diferencia; no se ajustan parámetros para que coincida.
    """
    esc = cargar_escenario("escenario_base")
    ref = cargar_json("referencia")["kishi_2020_cilindrico_1L"]
    genes = np.array([ref["q_incidente"]["valor"]] * 8
                     + [ref["diametro_cm"]["valor"],
                        1.0 / ref["tiempo_residencia_dias"]["valor"], 0.0, 0.0])
    r = simular(genes, esc, ConfigSimulacion(dias=40, T_C=35.0))
    # 0.67 g/L y 0.14 g L-1 d-1 calculados contra 1.33 y 0.27 publicados
    assert r.biomasa_final_gL[0] < ref["biomasa_min"]["valor"] * 0.7
    assert r.productividad_biomasa[0] < ref["productividad_min"]["valor"] * 0.7


def test_casa_10l_la_contabilidad_de_energia_es_correcta():
    """F5: 36 W × 24 h = 0.864 kWh/d. Solo se valida la contabilidad LED.

    La geometría se deriva de la eficacia supuesta y la temperatura es
    ambiental no controlada (se supone 25 C), así que la productividad del
    modelo no se usa para validar kWh/g (C9).
    """
    esc = cargar_escenario("escenario_base")
    ref = cargar_json("referencia")["reactor_casero_10L"]
    geo = ref["geometria_derivada"]
    cfg = ConfigSimulacion(dias=40, T_C=geo["temperatura_C"]["valor"],
                           area_m2=geo["area_m2"]["valor"])
    genes = np.array([ref["ppfd"]["valor"]] * 8
                     + [geo["espesor_cm"]["valor"], ref["dilucion_d"]["valor"], 0.0, 0.0])
    r = simular(genes, esc, cfg)
    consumo_diario = r.energia_led_kwh[0] / cfg.dias_eval
    assert consumo_diario == pytest.approx(geo["consumo_LED_diario_kwh"]["valor"], rel=1e-9)
    volumen_L = geo["area_m2"]["valor"] * geo["espesor_cm"]["valor"] / 100.0 * 1000.0
    assert volumen_L == pytest.approx(ref["volumen"]["valor"], rel=1e-3)
    # El modelo da ~0.19 g L-1 d-1 contra 0.12 publicados: se documenta, no se presenta como validado
    assert r.productividad_biomasa[0] > ref["productividad"]["valor"] * 1.3


def test_el_modelo_no_sobreestima_el_caso_de_farges():
    # Guarda de seguridad: si algún día el modelo sobreestima mucho, algo se rompió
    esc = cargar_escenario("escenario_base")
    ref = cargar_json("referencia")["farges_2009_continuo"]
    D = 1.0 / ref["tiempo_residencia"]["valor"]
    X = _biomasa_estacionaria(ref["q_incidente"]["valor"], ref["espesor"]["valor"] * 100.0,
                              ref["temperatura"]["valor"], D, esc)
    assert X < ref["biomasa_salida"]["valor"] * 1.10