import pytest
import numpy as np

from src.ag.individuo import cargar_config_ag, obtener_limites, generar_poblacion, genes_en_dominio, crear_rng
from src.ag.operadores import (
    cruce_sbx,
    mutacion_polinomial,
    seleccion_torneo_binario,
    seleccion_torneo_escalar,
    generar_descendencia,
)


@pytest.fixture
def config_ag():
    return cargar_config_ag()


def test_cruce_sbx_respeta_limites(config_ag):
    lim_inf, lim_sup = obtener_limites(config_ag)
    rng = crear_rng(123)
    p1 = rng.uniform(lim_inf, lim_sup)
    p2 = rng.uniform(lim_inf, lim_sup)

    for _ in range(20):
        h1, h2 = cruce_sbx(p1, p2, lim_inf, lim_sup, probabilidad_cruce=1.0, rng=rng)
        assert np.all(h1 >= lim_inf) and np.all(h1 <= lim_sup)
        assert np.all(h2 >= lim_inf) and np.all(h2 <= lim_sup)


def test_cruce_sbx_reproducibilidad_con_semilla(config_ag):
    lim_inf, lim_sup = obtener_limites(config_ag)
    p1 = np.full(12, 10.0)
    p2 = np.full(12, 20.0)

    h1_a, h2_a = cruce_sbx(p1, p2, lim_inf, lim_sup, rng=crear_rng(999))
    h1_b, h2_b = cruce_sbx(p1, p2, lim_inf, lim_sup, rng=crear_rng(999))

    np.testing.assert_array_equal(h1_a, h1_b)
    np.testing.assert_array_equal(h2_a, h2_b)


def test_mutacion_polinomial_respeta_limites(config_ag):
    lim_inf, lim_sup = obtener_limites(config_ag)
    rng = crear_rng(456)
    ind = rng.uniform(lim_inf, lim_sup)

    for _ in range(20):
        mutado = mutacion_polinomial(ind, lim_inf, lim_sup, probabilidad_mutacion=1.0, rng=rng)
        assert np.all(mutado >= lim_inf) and np.all(mutado <= lim_sup)


def test_mutacion_polinomial_reproducibilidad(config_ag):
    lim_inf, lim_sup = obtener_limites(config_ag)
    ind = np.full(12, 15.0)

    m1 = mutacion_polinomial(ind, lim_inf, lim_sup, rng=crear_rng(888))
    m2 = mutacion_polinomial(ind, lim_inf, lim_sup, rng=crear_rng(888))
    np.testing.assert_array_equal(m1, m2)


def test_seleccion_torneo_binario():
    rangos = np.array([0, 1, 0, 2])
    distancias = np.array([1.5, 0.5, 2.8, 0.1])

    # Diferente rango: gana el de menor rango (rango 0 le gana a rango 1)
    ganador = seleccion_torneo_binario(0, 1, rangos, distancias)
    assert ganador == 0

    # Mismo rango (0 vs 2, ambos rango 0): gana el de mayor distancia de hacinamiento (idx 2 tiene 2.8 > 1.5)
    ganador_mismo_rango = seleccion_torneo_binario(0, 2, rangos, distancias)
    assert ganador_mismo_rango == 2


def test_seleccion_torneo_escalar():
    aptitudes = np.array([10.5, 25.2, 8.1])
    assert seleccion_torneo_escalar(0, 1, aptitudes) == 1
    assert seleccion_torneo_escalar(0, 2, aptitudes) == 0


def test_generar_descendencia_dimensiones_y_dominio(config_ag):
    n = 16
    padres = generar_poblacion(n, config_ag)
    rangos = np.zeros(n, dtype=int)
    distancias = np.ones(n, dtype=float)

    hijos = generar_descendencia(padres, rangos, distancias, config_ag=config_ag, rng=crear_rng(42))
    assert isinstance(hijos, np.ndarray)
    assert hijos.shape == (n, 12)
    assert np.all(genes_en_dominio(hijos, config_ag))


def test_generar_descendencia_sin_aptitudes_es_value_error(config_ag):
    padres = generar_poblacion(6, config_ag, rng=crear_rng(1))

    # Modo escalar explícito sin aptitudes
    with pytest.raises(ValueError, match="aptitudes"):
        generar_descendencia(padres, modo_escalar=True, config_ag=config_ag, rng=crear_rng(2))

    # Sin frentes se cae al modo escalar: también debe fallar con mensaje claro
    with pytest.raises(ValueError, match="aptitudes"):
        generar_descendencia(padres, rangos_frente=None, config_ag=config_ag, rng=crear_rng(2))


def test_operadores_publicos_sin_rng_son_deterministas(config_ag):
    lim_inf, lim_sup = obtener_limites(config_ag)
    p1 = np.full(12, 10.0)
    p2 = np.full(12, 20.0)

    h1a, h2a = cruce_sbx(p1, p2, lim_inf, lim_sup)
    h1b, h2b = cruce_sbx(p1, p2, lim_inf, lim_sup)
    np.testing.assert_array_equal(h1a, h1b)
    np.testing.assert_array_equal(h2a, h2b)

    m1 = mutacion_polinomial(p1, lim_inf, lim_sup)
    m2 = mutacion_polinomial(p1, lim_inf, lim_sup)
    np.testing.assert_array_equal(m1, m2)

    rangos = np.zeros(2, dtype=int)
    distancias = np.ones(2, dtype=float)
    g1 = seleccion_torneo_binario(0, 1, rangos, distancias)
    g2 = seleccion_torneo_binario(0, 1, rangos, distancias)
    assert g1 == g2

    aptitudes = np.array([3.0, 3.0])
    e1 = seleccion_torneo_escalar(0, 1, aptitudes)
    e2 = seleccion_torneo_escalar(0, 1, aptitudes)
    assert e1 == e2

    padres = generar_poblacion(4, config_ag)
    d1 = generar_descendencia(padres, rangos_frente=np.zeros(4, dtype=int),
                              distancias_hacinamiento=np.ones(4), config_ag=config_ag)
    d2 = generar_descendencia(padres, rangos_frente=np.zeros(4, dtype=int),
                              distancias_hacinamiento=np.ones(4), config_ag=config_ag)
    np.testing.assert_array_equal(d1, d2)
