import pytest
import numpy as np

from src.ag.individuo import (
    cargar_config_ag,
    obtener_limites,
    crear_rng,
    generar_individuo,
    generar_poblacion,
    validar_genes,
    recortar_genes,
    genes_en_dominio,
)


@pytest.fixture
def config_ag():
    return cargar_config_ag()


def test_generar_individuo_forma_y_limites(config_ag):
    ind = generar_individuo(config_ag)
    assert isinstance(ind, np.ndarray)
    assert ind.shape == (12,)
    assert genes_en_dominio(ind, config_ag)


def test_generar_poblacion_forma_y_limites(config_ag):
    n = 25
    pob = generar_poblacion(n, config_ag)
    assert isinstance(pob, np.ndarray)
    assert pob.shape == (n, 12)
    en_dom = genes_en_dominio(pob, config_ag)
    assert np.all(en_dom)


def test_generar_poblacion_reproducibilidad_con_semilla(config_ag):
    rng1 = crear_rng(12345)
    rng2 = crear_rng(12345)
    pob1 = generar_poblacion(10, config_ag, rng=rng1)
    pob2 = generar_poblacion(10, config_ag, rng=rng2)
    np.testing.assert_array_equal(pob1, pob2)


def test_generar_poblacion_n_invalido(config_ag):
    with pytest.raises(ValueError, match="mayor a cero"):
        generar_poblacion(0, config_ag)
    with pytest.raises(ValueError, match="mayor a cero"):
        generar_poblacion(-5, config_ag)


def test_validar_genes_valido(config_ag):
    ind = generar_individuo(config_ag)
    validado = validar_genes(ind)
    assert validado.shape == (12,)

    pob = generar_poblacion(5, config_ag)
    validado_pob = validar_genes(pob)
    assert validado_pob.shape == (5, 12)


def test_validar_genes_dimension_incorrecta():
    with pytest.raises(ValueError, match="Se esperan 12 genes"):
        validar_genes(np.ones(10))
    with pytest.raises(ValueError, match="Se esperan 12 genes"):
        validar_genes(np.ones((4, 11)))


def test_validar_genes_escalar_es_value_error():
    with pytest.raises(ValueError, match="Se esperan 12 genes"):
        validar_genes(1.0)
    with pytest.raises(ValueError, match="Se esperan 12 genes"):
        validar_genes(5)


def test_validar_genes_nan_o_inf():
    ind = np.ones(12)
    ind[0] = np.nan
    with pytest.raises(ValueError, match="números finitos"):
        validar_genes(ind)

    ind[0] = np.inf
    with pytest.raises(ValueError, match="números finitos"):
        validar_genes(ind)


def test_validar_genes_negativo():
    ind = np.ones(12)
    ind[2] = -0.5
    with pytest.raises(ValueError, match="no pueden ser negativos"):
        validar_genes(ind)


def test_validar_genes_espesor_no_positivo():
    ind = np.ones(12)
    ind[8] = 0.0  # espesor_cultivo
    with pytest.raises(ValueError, match="estrictamente positivo"):
        validar_genes(ind)


def test_recortar_genes(config_ag):
    lim_inf, lim_sup = obtener_limites(config_ag)
    fuera = np.zeros(12)
    fuera[0] = -50.0       # menor que 0
    fuera[1] = 500.0       # mayor que 400
    fuera[8] = 0.5         # menor que 2.0 (espesor mínimo)
    fuera[9] = 1.0         # mayor que 0.6 (dilución máxima)

    recortado = recortar_genes(fuera, config_ag)
    assert recortado[0] == lim_inf[0]
    assert recortado[1] == lim_sup[1]
    assert recortado[8] == lim_inf[8]
    assert recortado[9] == lim_sup[9]
    assert genes_en_dominio(recortado, config_ag)


def test_genes_en_dominio(config_ag):
    ind_ok = generar_individuo(config_ag)
    assert genes_en_dominio(ind_ok, config_ag) is True or genes_en_dominio(ind_ok, config_ag) == True

    ind_malo = np.copy(ind_ok)
    ind_malo[0] = 450.0  # excede max de luz (400)
    assert bool(genes_en_dominio(ind_malo, config_ag)) is False
