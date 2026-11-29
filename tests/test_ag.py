import pytest
import numpy as np

from src.modelo.parametros import cargar_escenario
from src.ag.individuo import cargar_config_ag, genes_en_dominio
from src.ag.aptitud import EscalaNormalizacion
from src.ag.ag import (
    ordenamiento_no_dominado,
    calcular_distancia_hacinamiento,
    seleccionar_mejores_tres,
    ejecutar_ag,
    ResultadoAG,
)


@pytest.fixture
def escenario():
    return cargar_escenario()


@pytest.fixture
def config_ag():
    return cargar_config_ag()


def test_ordenamiento_no_dominado_con_restricciones():
    # 4 objetivos: [prod (+), energia (-), co2 (+), estres (-)]
    # A domina a B (ambos factibles)
    # C es infactible con violacion 0.1
    # D es infactible con violacion 0.5
    obj = np.array([
        [0.30, 0.20, 0.80, 10.0],  # A (factible, domina a B)
        [0.20, 0.30, 0.70, 20.0],  # B (factible, dominado por A)
        [0.90, 0.05, 0.99, 1.0],   # C (infactible v=0.1)
        [0.95, 0.01, 0.99, 0.5],   # D (infactible v=0.5)
    ])
    viol = np.array([0.0, 0.0, 0.1, 0.5])

    frentes, rangos = ordenamiento_no_dominado(obj, viol)

    # Frente 0: A (único no dominado factible)
    # Frente 1: B (factible, dominado por A)
    # Frente 2: C (infactible pero con menor violación que D)
    # Frente 3: D (mayor violación)
    assert 0 in frentes[0]
    assert 1 in frentes[1]
    assert 2 in frentes[2]
    assert 3 in frentes[3]
    assert rangos[0] == 0
    assert rangos[1] == 1
    assert rangos[2] == 2
    assert rangos[3] == 3


def test_calcular_distancia_hacinamiento():
    obj = np.array([
        [1.0, 10.0],
        [2.0, 8.0],
        [3.0, 5.0],
        [4.0, 2.0],
    ])
    frentes = [np.array([0, 1, 2, 3])]

    dist = calcular_distancia_hacinamiento(obj, frentes)
    assert np.isinf(dist[0])
    assert np.isinf(dist[3])
    assert np.isfinite(dist[1]) and dist[1] > 0
    assert np.isfinite(dist[2]) and dist[2] > 0


def test_ejecutar_ag_modo_demo_rapido_y_convergente(escenario, config_ag):
    # Escala fija pequeña para acelerar el arranque
    escala = EscalaNormalizacion(
        minimos=np.array([0.05, 0.05, 0.10, 0.0]),
        maximos=np.array([0.40, 1.50, 0.95, 200.0]),
    )

    res = ejecutar_ag(
        escenario=escenario,
        config_ag=config_ag,
        modo="demo",
        semilla=42,
        escala=escala,
    )

    assert isinstance(res, ResultadoAG)
    assert res.tiempo_ejecucion_s < 15.0  # R5: Demo rápida (muy inferior al límite de 30s)
    assert len(res.historial) == 16       # 15 generaciones + estado final

    # El frente de Pareto debe existir y cumplir los límites de dominio
    assert len(res.frente_pareto_genes) > 0
    assert np.all(genes_en_dominio(res.frente_pareto_genes, config_ag))

    # Los mejores tres deben estar estructurados
    assert len(res.mejores_tres) == 3
    for ind in res.mejores_tres:
        assert "criterio" in ind
        assert "genes" in ind
        assert len(ind["genes"]) == 12
        assert "objetivos" in ind
        assert len(ind["objetivos"]) == 4
        assert "aptitud_producto" in ind
        assert ind["aptitud_producto"] > 0


def test_ejecutar_ag_reproducibilidad_con_semilla(escenario, config_ag):
    escala = EscalaNormalizacion(
        minimos=np.array([0.05, 0.05, 0.10, 0.0]),
        maximos=np.array([0.40, 1.50, 0.95, 200.0]),
    )

    res1 = ejecutar_ag(escenario, config_ag, modo="demo", semilla=777, escala=escala)
    res2 = ejecutar_ag(escenario, config_ag, modo="demo", semilla=777, escala=escala)

    np.testing.assert_array_equal(res1.frente_pareto_genes, res2.frente_pareto_genes)
    np.testing.assert_array_equal(res1.frente_pareto_objetivos, res2.frente_pareto_objetivos)


def test_ejecutar_ag_callback(escenario, config_ag):
    escala = EscalaNormalizacion(
        minimos=np.array([0.05, 0.05, 0.10, 0.0]),
        maximos=np.array([0.40, 1.50, 0.95, 200.0]),
    )
    llamadas = []

    def cb(item):
        llamadas.append(item.generacion)

    ejecutar_ag(escenario, config_ag, modo="demo", semilla=42, escala=escala, callback=cb)
    assert len(llamadas) == 15
