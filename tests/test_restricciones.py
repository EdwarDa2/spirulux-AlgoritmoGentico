import pytest
import numpy as np

from src.ag.individuo import cargar_config_ag, generar_individuo, generar_poblacion
from src.ag.restricciones import (
    calcular_violacion_dominio,
    es_factible,
    calcular_violacion_total,
    domina_con_restricciones,
    clasificar_factibilidad,
    DIRECCIONES_OBJETIVOS,
)


@pytest.fixture
def config_ag():
    return cargar_config_ag()


def test_calcular_violacion_dominio_en_rango(config_ag):
    ind = generar_individuo(config_ag)
    viol = calcular_violacion_dominio(ind, config_ag)
    assert viol == 0.0

    pob = generar_poblacion(10, config_ag)
    viol_pob = calcular_violacion_dominio(pob, config_ag)
    assert isinstance(viol_pob, np.ndarray)
    assert len(viol_pob) == 10
    np.testing.assert_array_equal(viol_pob, np.zeros(10))


def test_calcular_violacion_dominio_fuera_de_rango(config_ag):
    ind = generar_individuo(config_ag)
    ind[0] = 500.0  # max es 400 -> exceso 100/400 = 0.25
    viol = calcular_violacion_dominio(ind, config_ag)
    assert viol == pytest.approx(0.25, abs=1e-5)

    ind[0] = 600.0  # mayor exceso -> monotonía
    viol2 = calcular_violacion_dominio(ind, config_ag)
    assert viol2 > viol


def test_es_factible():
    assert es_factible(0.0) is True
    assert es_factible(1e-7) is True
    assert es_factible(0.05) is False

    arr = np.array([0.0, 1e-8, 0.1, 2.5])
    resultado = es_factible(arr)
    np.testing.assert_array_equal(resultado, [True, True, False, False])


def test_calcular_violacion_total(config_ag):
    v_sim = 0.5
    ind_ok = generar_individuo(config_ag)
    assert calcular_violacion_total(v_sim, ind_ok, config_ag) == 0.5

    ind_fuera = np.copy(ind_ok)
    ind_fuera[0] = 500.0  # +0.25
    assert calcular_violacion_total(v_sim, ind_fuera, config_ag) == pytest.approx(0.75)


def test_domina_con_restricciones_factible_vs_infactible():
    # Caso 1: A factible y B infactible -> A domina a B independientemente de los objetivos
    obj_a = np.array([0.1, 1.0, 0.2, 50.0])  # objetivos peores
    viol_a = 0.0

    obj_b = np.array([0.9, 0.1, 0.9, 5.0])   # objetivos excelentes pero infactible
    viol_b = 0.15

    assert domina_con_restricciones(obj_a, viol_a, obj_b, viol_b) is True
    assert domina_con_restricciones(obj_b, viol_b, obj_a, viol_a) is False


def test_domina_con_restricciones_ambos_infactibles():
    # Caso 2: ambos infactibles -> gana el de menor violación
    obj_a = np.array([0.1, 1.0, 0.2, 50.0])
    viol_a = 0.05

    obj_b = np.array([0.9, 0.1, 0.9, 5.0])
    viol_b = 0.20

    assert domina_con_restricciones(obj_a, viol_a, obj_b, viol_b) is True
    assert domina_con_restricciones(obj_b, viol_b, obj_a, viol_a) is False

    # Misma violación -> ninguno domina al otro
    assert domina_con_restricciones(obj_a, viol_a, obj_b, viol_a) is False


def test_domina_con_restricciones_ambos_factibles_pareto():
    # Objetivos: [prod (+), energia (-), co2 (+), estres (-)]
    viol = 0.0

    # A domina a B: igual en prod, mejor en energia (menor), igual en co2, igual en estres
    obj_a = np.array([0.25, 0.10, 0.80, 10.0])
    obj_b = np.array([0.25, 0.20, 0.80, 10.0])
    assert domina_con_restricciones(obj_a, viol, obj_b, viol) is True
    assert domina_con_restricciones(obj_b, viol, obj_a, viol) is False

    # Soluciones no dominadas (trade-off: A tiene mejor productividad pero gasta más energía)
    obj_c = np.array([0.35, 0.25, 0.80, 10.0])
    assert domina_con_restricciones(obj_a, viol, obj_c, viol) is False
    assert domina_con_restricciones(obj_c, viol, obj_a, viol) is False


def test_clasificar_factibilidad():
    violaciones = np.array([0.0, 0.12, 0.0, 0.0, 1.5])
    idx_factibles, idx_infactibles = clasificar_factibilidad(violaciones)
    np.testing.assert_array_equal(idx_factibles, [0, 2, 3])
    np.testing.assert_array_equal(idx_infactibles, [1, 4])
