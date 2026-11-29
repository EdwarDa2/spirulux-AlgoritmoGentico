import pytest
import numpy as np

from src.modelo.parametros import cargar_escenario
from src.ag.individuo import cargar_config_ag, generar_poblacion
from src.ag.aptitud import (
    EscalaNormalizacion,
    estimar_rangos_normalizacion,
    calcular_aptitud_producto,
    calcular_terminos_normalizados,
    evaluar_poblacion,
)
from src.ag.restricciones import TOL_FACTIBILIDAD


@pytest.fixture
def escenario():
    return cargar_escenario()


@pytest.fixture
def config_ag():
    return cargar_config_ag()


@pytest.fixture
def escala_fija():
    return EscalaNormalizacion(
        minimos=np.array([0.05, 0.05, 0.10, 0.0]),
        maximos=np.array([0.40, 1.50, 0.95, 200.0]),
    )


def test_escala_normalizacion_validacion():
    with pytest.raises(ValueError, match="forma"):
        EscalaNormalizacion(minimos=np.array([0.1, 0.2]), maximos=np.array([0.5, 0.6]))

    with pytest.raises(ValueError, match="menor"):
        EscalaNormalizacion(
            minimos=np.array([0.1, 0.5, 0.2, 0.0]),
            maximos=np.array([0.1, 0.4, 0.8, 10.0]),  # min >= max en 0 y 1
        )


def test_estimar_rangos_normalizacion(escenario, config_ag):
    # Usar n_muestras pequeña para velocidad de pruebas
    escala = estimar_rangos_normalizacion(escenario, config_ag=config_ag, n_muestras=10)
    assert isinstance(escala, EscalaNormalizacion)
    assert escala.minimos.shape == (4,)
    assert escala.maximos.shape == (4,)
    assert np.all(escala.minimos < escala.maximos)
    assert np.all(escala.minimos >= 0)


def test_calcular_aptitud_producto_forma_y_positividad(escala_fija):
    obj = np.array([
        [0.25, 0.30, 0.70, 20.0],
        [0.10, 0.80, 0.40, 50.0],
        [0.35, 0.15, 0.90, 5.0],
    ])
    viol = np.array([0.0, 0.1, 0.0])

    apt = calcular_aptitud_producto(obj, viol, escala_fija)
    assert isinstance(apt, np.ndarray)
    assert apt.shape == (3,)
    assert np.all(apt > 0)
    assert np.all(np.isfinite(apt))

    # Caso escalar 1D
    apt_single = calcular_aptitud_producto(obj[0], viol[0], escala_fija)
    assert isinstance(apt_single, float)
    assert apt_single > 0


def test_monotonia_aptitud_maximizar(escala_fija):
    # Maximizar productividad (índice 0)
    base = np.array([0.20, 0.30, 0.60, 20.0])
    mejor_prod = np.array([0.30, 0.30, 0.60, 20.0])

    apt_base = calcular_aptitud_producto(base, 0.0, escala_fija)
    apt_mejor = calcular_aptitud_producto(mejor_prod, 0.0, escala_fija)
    assert apt_mejor > apt_base

    # Maximizar eficiencia CO2 (índice 2)
    mejor_co2 = np.array([0.20, 0.30, 0.90, 20.0])
    apt_co2 = calcular_aptitud_producto(mejor_co2, 0.0, escala_fija)
    assert apt_co2 > apt_base


def test_monotonia_aptitud_minimizar(escala_fija):
    base = np.array([0.20, 0.50, 0.60, 50.0])

    # Minimizar energía por gramo (índice 1): menor valor debe dar MAYOR aptitud (inverso)
    menor_energia = np.array([0.20, 0.20, 0.60, 50.0])
    apt_base = calcular_aptitud_producto(base, 0.0, escala_fija)
    apt_energia = calcular_aptitud_producto(menor_energia, 0.0, escala_fija)
    assert apt_energia > apt_base

    # Minimizar estrés lumínico (índice 3): menor valor debe dar MAYOR aptitud
    menor_estres = np.array([0.20, 0.50, 0.60, 5.0])
    apt_estres = calcular_aptitud_producto(menor_estres, 0.0, escala_fija)
    assert apt_estres > apt_base


def test_penalizacion_por_violacion(escala_fija):
    obj = np.array([0.25, 0.30, 0.70, 20.0])
    apt_factible = calcular_aptitud_producto(obj, 0.0, escala_fija)
    apt_violada = calcular_aptitud_producto(obj, 0.5, escala_fija)
    apt_muy_violada = calcular_aptitud_producto(obj, 2.0, escala_fija)

    assert apt_factible > apt_violada > apt_muy_violada
    assert apt_violada == pytest.approx(apt_factible / (1.0 + 0.5 - TOL_FACTIBILIDAD), rel=1e-5)
    assert apt_muy_violada == pytest.approx(apt_factible / (1.0 + 2.0 - TOL_FACTIBILIDAD), rel=1e-5)

    # Violaciones por debajo de la tolerancia no penalizan (misma tolerancia
    # que usa es_factible y la dominancia con restricciones).
    assert calcular_aptitud_producto(obj, 5e-7, escala_fija) == pytest.approx(apt_factible)


def test_sin_division_entre_cero_con_valores_extremos(escala_fija):
    # Valores en cero y negativos no deben romper ni dar NaN/Inf gracias a epsilon y z bounded
    obj_extremo = np.array([0.0, 0.0, 0.0, 0.0])
    apt = calcular_aptitud_producto(obj_extremo, 0.0, escala_fija, epsilon=1e-6)
    assert np.isfinite(apt)
    assert apt > 0

    with pytest.raises(ValueError, match="epsilon"):
        calcular_aptitud_producto(obj_extremo, 0.0, escala_fija, epsilon=0.0)


def test_evaluar_poblacion_integracion_con_simulador(escenario, config_ag, escala_fija):
    n = 6
    pob = generar_poblacion(n, config_ag)
    evaluacion = evaluar_poblacion(pob, escenario, config_ag=config_ag, escala=escala_fija)

    assert evaluacion.genes.shape == (n, 12)
    assert evaluacion.objetivos.shape == (n, 4)
    assert evaluacion.violacion.shape == (n,)
    assert evaluacion.aptitud_producto.shape == (n,)
    assert evaluacion.factible.shape == (n,)
    assert np.all(np.isfinite(evaluacion.aptitud_producto))
    assert np.all(evaluacion.aptitud_producto > 0)


def test_rango_de_cada_termino_esta_en_uno_diez(escala_fija):
    obj_min = np.array([0.05, 0.05, 0.10, 0.0])
    obj_max = np.array([0.40, 1.50, 0.95, 200.0])

    terminos = calcular_terminos_normalizados(np.vstack([obj_min, obj_max]), escala_fija)
    assert terminos.shape == (2, 4)
    assert np.all(terminos >= 1.0 - 1e-4)
    assert np.all(terminos <= 10.0 + 1e-4)
    # Maximizaciones crecen con el objetivo; minimizaciones decrecen.
    np.testing.assert_allclose(terminos[0], [1.0, 10.0, 1.0, 10.0], atol=1e-4)
    np.testing.assert_allclose(terminos[1], [10.0, 1.0, 10.0, 1.0], atol=1e-4)

    # Valores fuera del rango se recortan: no pueden superar el término 10.
    fuera = np.array([1000.0, -5.0, 1000.0, -5.0])
    t_fuera = calcular_terminos_normalizados(fuera, escala_fija)
    np.testing.assert_allclose(t_fuera[0], [10.0, 10.0, 10.0, 10.0], atol=1e-4)


def test_mejorar_energia_o_estres_tambien_mejora_la_aptitud(escala_fija):
    base = np.array([0.20, 1.0, 0.60, 100.0])
    menos_energia = base.copy()
    menos_energia[1] = 0.10
    menos_estres = base.copy()
    menos_estres[3] = 10.0

    apt_base = calcular_aptitud_producto(base, 0.0, escala_fija)
    assert calcular_aptitud_producto(menos_energia, 0.0, escala_fija) > apt_base
    assert calcular_aptitud_producto(menos_estres, 0.0, escala_fija) > apt_base


def test_violacion_con_forma_columna_no_hace_broadcast(escala_fija):
    obj = np.array([
        [0.25, 0.30, 0.70, 20.0],
        [0.10, 0.80, 0.40, 50.0],
        [0.35, 0.15, 0.90, 5.0],
    ])
    v = np.array([0.0, 0.1, 0.0])
    apt_plana = calcular_aptitud_producto(obj, v, escala_fija)
    apt_columna = calcular_aptitud_producto(obj, v.reshape(3, 1), escala_fija)

    assert apt_columna.shape == (3,)
    np.testing.assert_allclose(apt_columna, apt_plana)

    with pytest.raises(ValueError, match="violación"):
        calcular_aptitud_producto(obj, np.array([[0.0], [0.1]]), escala_fija)
