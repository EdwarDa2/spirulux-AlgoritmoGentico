import copy
import pytest
import numpy as np

from src.modelo.simulador import NOMBRES_GENES
from src.ag.individuo import (
    cargar_config_ag,
    validar_config_ag,
    obtener_limites,
)


@pytest.fixture
def config_ag():
    return cargar_config_ag()


def test_ag_json_existe_y_carga(config_ag):
    assert isinstance(config_ag, dict)
    assert "descripcion" in config_ag
    assert config_ag["semilla"] == 42


def test_estan_todas_las_secciones_requeridas(config_ag):
    secciones = (
        "descripcion",
        "semilla",
        "algoritmo",
        "aptitud",
        "limites_genes",
        "modo_demo",
        "modo_completo",
        "baselines",
    )
    for s in secciones:
        assert s in config_ag


def test_los_12_genes_estan_definidos_y_coinciden_con_nombres_genes(config_ag):
    limites = config_ag["limites_genes"]
    assert len(limites) == 12
    for gen in NOMBRES_GENES:
        assert gen in limites
        assert "min" in limites[gen]
        assert "max" in limites[gen]
        assert "unidad" in limites[gen]


def test_limites_numericos_coherentes_y_decision_a1(config_ag):
    limites = config_ag["limites_genes"]
    for i in range(1, 9):
        assert limites[f"luz_bloque_{i}"]["min"] == 0.0
        assert limites[f"luz_bloque_{i}"]["max"] == 400.0

    assert limites["espesor_cultivo"]["min"] == 2.0
    assert limites["espesor_cultivo"]["max"] == 10.0

    assert limites["tasa_dilucion"]["min"] == 0.05
    assert limites["tasa_dilucion"]["max"] == 0.6

    assert limites["inyeccion_co2"]["min"] == 0.0
    assert limites["inyeccion_co2"]["max"] == 2.0

    assert limites["potencia_mezclado"]["min"] == 5.0
    assert limites["potencia_mezclado"]["max"] == 100.0


def test_espesor_cultivo_estrictamente_positivo(config_ag):
    assert config_ag["limites_genes"]["espesor_cultivo"]["min"] > 0


def test_obtener_limites_forma_y_orden(config_ag):
    lim_inf, lim_sup = obtener_limites(config_ag)
    assert isinstance(lim_inf, np.ndarray)
    assert isinstance(lim_sup, np.ndarray)
    assert lim_inf.shape == (12,)
    assert lim_sup.shape == (12,)
    assert np.all(lim_inf < lim_sup)
    assert np.all(lim_inf >= 0)
    # El gen 8 (índice 8: espesor_cultivo) debe ser > 0
    assert lim_inf[8] == 2.0
    assert lim_sup[8] == 10.0


def test_parametros_algoritmo_y_aptitud(config_ag):
    alg = config_ag["algoritmo"]
    # El tamaño de población y las generaciones se definen solo en los modos;
    # evitar duplicarlos aquí para que exista un único mecanismo.
    assert "tamano_poblacion" not in alg
    assert "generaciones" not in alg
    assert 0.0 < alg["probabilidad_cruce"] <= 1.0
    assert 0.0 < alg["probabilidad_mutacion"] <= 1.0
    assert alg["eta_cruce"] > 0
    assert alg["eta_mutacion"] > 0

    apt = config_ag["aptitud"]
    assert apt["epsilon"] > 0
    assert apt["n_muestras_normalizacion"] > 0
    assert isinstance(apt["modo_escalar"], bool)


def test_modo_demo_vs_completo(config_ag):
    demo = config_ag["modo_demo"]
    comp = config_ag["modo_completo"]
    assert demo["tamano_poblacion"] <= comp["tamano_poblacion"]
    assert demo["generaciones"] < comp["generaciones"]


def test_baselines_estan_completos(config_ag):
    base = config_ag["baselines"]
    assert "luz_continua" in base
    assert "soluciones_aleatorias" in base

    luz_cont = base["luz_continua"]
    for gen in NOMBRES_GENES:
        assert gen in luz_cont

    assert base["soluciones_aleatorias"]["n_muestras"] > 0


def test_validacion_detecta_errores_en_estructura(config_ag):
    # Falta sección
    invalido = copy.deepcopy(config_ag)
    del invalido["limites_genes"]
    with pytest.raises(ValueError, match="Falta la sección requerida 'limites_genes'"):
        validar_config_ag(invalido)

    # Límite negativo
    invalido = copy.deepcopy(config_ag)
    invalido["limites_genes"]["luz_bloque_1"]["min"] = -10.0
    with pytest.raises(ValueError, match="no puede ser negativo"):
        validar_config_ag(invalido)

    # Min >= Max
    invalido = copy.deepcopy(config_ag)
    invalido["limites_genes"]["espesor_cultivo"]["min"] = 15.0
    with pytest.raises(ValueError, match="debe ser menor que el máximo"):
        validar_config_ag(invalido)

    # Espesor cero o negativo
    invalido = copy.deepcopy(config_ag)
    invalido["limites_genes"]["espesor_cultivo"]["min"] = 0.0
    with pytest.raises(ValueError, match="estrictamente > 0"):
        validar_config_ag(invalido)


def test_validacion_rechaza_tipos_incorrectos_con_value_error(config_ag):
    # Los booleanos no se aceptan como semilla aunque Python los trate como int
    invalido = copy.deepcopy(config_ag)
    invalido["semilla"] = True
    with pytest.raises(ValueError, match="semilla.*entero"):
        validar_config_ag(invalido)

    # Límites de genes con tipo incorrecto: ValueError claro, nunca TypeError
    for valor in ("2.0", None, True):
        invalido = copy.deepcopy(config_ag)
        invalido["limites_genes"]["espesor_cultivo"]["min"] = valor
        with pytest.raises(ValueError, match="espesor_cultivo.min.*número"):
            validar_config_ag(invalido)

    invalido = copy.deepcopy(config_ag)
    invalido["limites_genes"]["luz_bloque_1"] = [0.0, 400.0]
    with pytest.raises(ValueError, match="definición del gen.*objeto"):
        validar_config_ag(invalido)

    for campo in ("probabilidad_cruce", "eta_mutacion"):
        invalido = copy.deepcopy(config_ag)
        invalido["algoritmo"][campo] = "alto"
        with pytest.raises(ValueError, match=f"algoritmo.{campo}.*número"):
            validar_config_ag(invalido)

    invalido = copy.deepcopy(config_ag)
    invalido["modo_demo"]["generaciones"] = True
    with pytest.raises(ValueError, match="modo_demo.generaciones.*entero positivo"):
        validar_config_ag(invalido)
