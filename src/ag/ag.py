"""Motor principal del Algoritmo Genético Multiobjetivo (NSGA-II) para SpiruLux.

Características:
- Ordenamiento no dominado rápido con restricciones de Deb (2002).
- Distancia de hacinamiento (crowding distance) para preservación de diversidad.
- Historial generacional de métricas.
- Selección estructurada de los tres mejores individuos representativos.
- Determinismo por semilla fija.
- Modo demo rápido y modo completo.
"""
import time
from dataclasses import dataclass, fields
from typing import Optional, Dict, Any, List, Tuple, Union, Callable

import numpy as np

from src.ag.individuo import cargar_config_ag, generar_poblacion, crear_rng, obtener_limites
from src.ag.restricciones import (
    domina_con_restricciones,
    DIRECCIONES_OBJETIVOS,
    TOL_FACTIBILIDAD,
)
from src.ag.aptitud import (
    EscalaNormalizacion,
    EvaluacionPoblacion,
    estimar_rangos_normalizacion,
    evaluar_poblacion,
    calcular_aptitud_producto,
)
from src.ag.operadores import generar_descendencia
from src.modelo.simulador import ConfigSimulacion, ResultadoSimulacion, OBJETIVOS, NOMBRES_GENES


@dataclass
class HistorialGeneracion:
    """Métricas registradas en cada generación del algoritmo."""
    generacion: int
    mejor_aptitud: float
    aptitud_promedio: float
    n_factibles: int
    min_violacion: float
    tamano_frente_pareto: int


@dataclass
class ResultadoAG:
    """Resultado completo de la ejecución del algoritmo genético."""
    frente_pareto_genes: np.ndarray        # (K, 12)
    frente_pareto_objetivos: np.ndarray    # (K, 4)
    frente_pareto_violacion: np.ndarray    # (K,)
    frente_pareto_aptitud: np.ndarray      # (K,)
    poblacion_final: EvaluacionPoblacion
    frentes: List[np.ndarray]
    distancias_hacinamiento: np.ndarray
    mejores_tres: List[Dict[str, Any]]
    historial: List[HistorialGeneracion]
    tiempo_ejecucion_s: float
    escala: EscalaNormalizacion


def ordenamiento_no_dominado(
    objetivos: np.ndarray,
    violaciones: np.ndarray,
    direcciones: Optional[np.ndarray] = None,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Clasificación no dominada rápida de Deb (2002) incorporando restricciones.

    Retorna:
    - frentes: Lista de arreglos con los índices de cada frente [F0, F1, ...]
    - rangos: Arreglo (N,) con el índice de frente al que pertenece cada individuo.
    """
    if direcciones is None:
        direcciones = DIRECCIONES_OBJETIVOS

    n = len(objetivos)
    dominados_por = [[] for _ in range(n)]  # S_p
    n_dominadores = np.zeros(n, dtype=int)  # n_p
    rangos = np.full(n, -1, dtype=int)

    for i in range(n):
        for j in range(i + 1, n):
            i_domina_j = domina_con_restricciones(
                objetivos[i], violaciones[i], objetivos[j], violaciones[j], direcciones
            )
            j_domina_i = domina_con_restricciones(
                objetivos[j], violaciones[j], objetivos[i], violaciones[i], direcciones
            )

            if i_domina_j:
                dominados_por[i].append(j)
                n_dominadores[j] += 1
            elif j_domina_i:
                dominados_por[j].append(i)
                n_dominadores[i] += 1

    frentes: List[np.ndarray] = []
    frente_actual = np.where(n_dominadores == 0)[0]
    rango_actual = 0

    while len(frente_actual) > 0:
        frentes.append(frente_actual)
        rangos[frente_actual] = rango_actual
        siguiente_frente = []

        for p in frente_actual:
            for q in dominados_por[p]:
                n_dominadores[q] -= 1
                if n_dominadores[q] == 0:
                    siguiente_frente.append(q)

        frente_actual = np.array(siguiente_frente, dtype=int)
        rango_actual += 1

    return frentes, rangos


def calcular_distancia_hacinamiento(
    objetivos: np.ndarray,
    frentes: List[np.ndarray],
    epsilon: float = 1e-9,
) -> np.ndarray:
    """Calcula la distancia de hacinamiento (crowding distance) por cada frente.

    Los extremos en cada objetivo reciben infinito. Los puntos interiores suman
    la distancia euclídea normalizada entre vecinos inmediatos.
    """
    n = len(objetivos)
    distancias = np.zeros(n, dtype=float)
    n_obj = objetivos.shape[1]

    for frente in frentes:
        if len(frente) <= 2:
            distancias[frente] = np.inf
            continue

        distancias[frente] = 0.0

        for m in range(n_obj):
            valores = objetivos[frente, m]
            orden = np.argsort(valores)
            frente_ordenado = frente[orden]

            # Puntos frontera en este objetivo
            distancias[frente_ordenado[0]] = np.inf
            distancias[frente_ordenado[-1]] = np.inf

            val_min = valores[orden[0]]
            val_max = valores[orden[-1]]
            rango = (val_max - val_min) + epsilon

            for i in range(1, len(frente) - 1):
                idx = frente_ordenado[i]
                if not np.isinf(distancias[idx]):
                    dist = (valores[orden[i + 1]] - valores[orden[i - 1]]) / rango
                    distancias[idx] += dist

    return distancias


def seleccionar_mejores_tres(
    evaluacion: EvaluacionPoblacion,
    frentes: List[np.ndarray],
) -> List[Dict[str, Any]]:
    """Extrae tres individuos distintos, recorriendo los frentes en orden.

    Para cada criterio se toma el mejor individuo que todavía no haya sido
    elegido; si el frente actual ya fue agotado, se continúa con el siguiente:

    1. 'Mejor equilibrio global': mayor aptitud en producto.
    2. 'Máxima productividad de biomasa': mayor objetivo 0.
    3. 'Mayor eficiencia energética': menor objetivo 1 (kWh/g).
    """
    frentes_validos = [f for f in frentes if len(f) > 0] if frentes else []
    if not frentes_validos:
        frentes_validos = [np.arange(len(evaluacion.genes))]

    if np.unique(np.concatenate(frentes_validos)).size < 3:
        raise ValueError("Se requieren al menos tres individuos distintos para seleccionar los mejores tres")

    apt = evaluacion.aptitud_producto
    obj = evaluacion.objetivos
    ya_elegidos: set = set()

    def elegir(score: np.ndarray, maximizar: bool) -> Optional[int]:
        """Devuelve el mejor índice global disponible, cayendo al siguiente frente."""
        for frente in frentes_validos:
            candidatos = np.asarray([i for i in frente if int(i) not in ya_elegidos], dtype=int)
            if candidatos.size == 0:
                continue
            valores = score[candidatos]
            mejor_local = int(np.argmax(valores) if maximizar else np.argmin(valores))
            return int(candidatos[mejor_local])
        return None

    planes = [
        ("Mejor equilibrio global (aptitud en producto)", apt, True),
        ("Máxima productividad de biomasa", obj[:, 0], True),
        ("Mayor eficiencia energética (menor kWh/g)", obj[:, 1], False),
    ]

    seleccionados = []
    for etiqueta, score, maximizar in planes:
        idx_global = elegir(score, maximizar)
        if idx_global is None:
            raise ValueError("No hay suficientes individuos distintos para seleccionar los mejores tres")
        ya_elegidos.add(idx_global)
        seleccionados.append({
            "criterio": etiqueta,
            "indice_global": idx_global,
            "genes": {NOMBRES_GENES[k]: float(evaluacion.genes[idx_global, k]) for k in range(12)},
            "genes_arreglo": np.copy(evaluacion.genes[idx_global]),
            "objetivos": {OBJETIVOS[k]: float(obj[idx_global, k]) for k in range(4)},
            "objetivos_arreglo": np.copy(obj[idx_global]),
            "aptitud_producto": float(apt[idx_global]),
            "violacion": float(evaluacion.violacion[idx_global]),
            "factible": bool(evaluacion.violacion[idx_global] <= TOL_FACTIBILIDAD),
        })

    return seleccionados


def _concatenar_resultado_seleccionado(
    eval_actual: EvaluacionPoblacion,
    eval_hijos: EvaluacionPoblacion,
    idx_sel: np.ndarray,
) -> ResultadoSimulacion:
    """Concatena los resultados de P_t y Q_t y conserva solo los índices seleccionados.

    Todos los campos de tipo arreglo quedan alineados con los genes finales;
    'series' se deja en None (las evaluaciones internas no guardan series).
    """
    r_actual = eval_actual.resultado_simulacion
    r_hijos = eval_hijos.resultado_simulacion
    valores: Dict[str, Any] = {}

    for campo in fields(r_actual):
        nombre = campo.name
        actual = getattr(r_actual, nombre)
        hijos = getattr(r_hijos, nombre)
        if nombre == "series":
            valores[nombre] = None
        elif isinstance(actual, np.ndarray):
            valores[nombre] = np.concatenate([actual, hijos])[idx_sel]
        else:
            valores[nombre] = actual  # p. ej. 'advertencias' (lista)

    return ResultadoSimulacion(**valores)


def ejecutar_ag(
    escenario: Dict[str, Any],
    config_ag: Optional[Dict[str, Any]] = None,
    config_sim: Optional[ConfigSimulacion] = None,
    modo: str = "demo",
    semilla: Optional[int] = None,
    escala: Optional[EscalaNormalizacion] = None,
    callback: Optional[Callable[[HistorialGeneracion], None]] = None,
) -> ResultadoAG:
    """Ejecuta el Algoritmo Genético Multiobjetivo NSGA-II de SpiruLux."""
    if modo not in ("demo", "completo"):
        raise ValueError(f"modo debe ser 'demo' o 'completo', se recibió {modo!r}")

    t_inicio = time.perf_counter()

    if config_ag is None:
        config_ag = cargar_config_ag()

    rng = crear_rng(semilla=semilla, config_ag=config_ag)

    # Parámetros según modo de ejecución
    if modo == "demo":
        cfg_modo = config_ag.get("modo_demo", {})
    else:
        cfg_modo = config_ag.get("modo_completo", {})

    n_poblacion = int(cfg_modo.get("tamano_poblacion", 30 if modo == "demo" else 100))
    n_generaciones = int(cfg_modo.get("generaciones", 15 if modo == "demo" else 50))
    modo_escalar = bool(config_ag.get("aptitud", {}).get("modo_escalar", False))

    # Estimar escala de normalización si no se suministra
    if escala is None:
        escala = estimar_rangos_normalizacion(
            escenario, config_ag=config_ag, config_sim=config_sim, rng=rng
        )

    # Población inicial P_0
    poblacion_actual = generar_poblacion(n_poblacion, config_ag=config_ag, rng=rng)
    eval_actual = evaluar_poblacion(
        poblacion_actual, escenario, config_ag=config_ag, config_sim=config_sim, escala=escala
    )

    frentes, rangos = ordenamiento_no_dominado(eval_actual.objetivos, eval_actual.violacion)
    distancias = calcular_distancia_hacinamiento(eval_actual.objetivos, frentes)

    historial: List[HistorialGeneracion] = []

    for gen in range(n_generaciones):
        # Registrar métricas
        mejor_apt = float(np.max(eval_actual.aptitud_producto))
        prom_apt = float(np.mean(eval_actual.aptitud_producto))
        n_factibles = int(np.sum(eval_actual.factible))
        min_viol = float(np.min(eval_actual.violacion))
        tam_pareto = len(frentes[0])

        item_hist = HistorialGeneracion(
            generacion=gen,
            mejor_aptitud=mejor_apt,
            aptitud_promedio=prom_apt,
            n_factibles=n_factibles,
            min_violacion=min_viol,
            tamano_frente_pareto=tam_pareto,
        )
        historial.append(item_hist)
        if callback is not None:
            callback(item_hist)

        # 1. Generar descendencia Q_t
        hijos = generar_descendencia(
            poblacion_padres=eval_actual.genes,
            rangos_frente=rangos,
            distancias_hacinamiento=distancias,
            aptitudes=eval_actual.aptitud_producto,
            config_ag=config_ag,
            rng=rng,
            modo_escalar=modo_escalar,
        )

        # 2. Evaluar descendencia
        eval_hijos = evaluar_poblacion(
            hijos, escenario, config_ag=config_ag, config_sim=config_sim, escala=escala
        )

        # 3. Población combinada R_t = P_t U Q_t (tamaño 2N)
        genes_rt = np.vstack([eval_actual.genes, eval_hijos.genes])
        obj_rt = np.vstack([eval_actual.objetivos, eval_hijos.objetivos])
        viol_rt = np.concatenate([eval_actual.violacion, eval_hijos.violacion])
        apt_rt = np.concatenate([eval_actual.aptitud_producto, eval_hijos.aptitud_producto])
        fact_rt = np.concatenate([eval_actual.factible, eval_hijos.factible])

        # 4. Clasificación no dominada en R_t
        frentes_rt, rangos_rt = ordenamiento_no_dominado(obj_rt, viol_rt)
        distancias_rt = calcular_distancia_hacinamiento(obj_rt, frentes_rt)

        # 5. Selección elitista para formar P_{t+1} (tamaño N)
        indices_nueva_poblacion = []
        for frente in frentes_rt:
            if len(indices_nueva_poblacion) + len(frente) <= n_poblacion:
                indices_nueva_poblacion.extend(frente.tolist())
            else:
                # El frente excede el cupo: ordenar por distancia de hacinamiento descendente
                cupos_restantes = n_poblacion - len(indices_nueva_poblacion)
                distancias_frente = distancias_rt[frente]
                orden_hacinamiento = np.argsort(distancias_frente)[::-1]
                seleccionados = frente[orden_hacinamiento[:cupos_restantes]]
                indices_nueva_poblacion.extend(seleccionados.tolist())
                break

        idx_sel = np.array(indices_nueva_poblacion, dtype=int)

        # Actualizar evaluación actual
        poblacion_actual = genes_rt[idx_sel]
        eval_actual = EvaluacionPoblacion(
            genes=poblacion_actual,
            objetivos=obj_rt[idx_sel],
            violacion=viol_rt[idx_sel],
            aptitud_producto=apt_rt[idx_sel],
            factible=fact_rt[idx_sel],
            resultado_simulacion=_concatenar_resultado_seleccionado(eval_actual, eval_hijos, idx_sel),
            escala=escala,
        )

        frentes, rangos = ordenamiento_no_dominado(eval_actual.objetivos, eval_actual.violacion)
        distancias = calcular_distancia_hacinamiento(eval_actual.objetivos, frentes)

    # Registro final
    historial.append(HistorialGeneracion(
        generacion=n_generaciones,
        mejor_aptitud=float(np.max(eval_actual.aptitud_producto)),
        aptitud_promedio=float(np.mean(eval_actual.aptitud_producto)),
        n_factibles=int(np.sum(eval_actual.factible)),
        min_violacion=float(np.min(eval_actual.violacion)),
        tamano_frente_pareto=len(frentes[0]),
    ))

    # Extraer Frente de Pareto final
    idx_pareto = frentes[0]
    mejores_tres = seleccionar_mejores_tres(eval_actual, frentes)
    t_fin = time.perf_counter()

    return ResultadoAG(
        frente_pareto_genes=eval_actual.genes[idx_pareto],
        frente_pareto_objetivos=eval_actual.objetivos[idx_pareto],
        frente_pareto_violacion=eval_actual.violacion[idx_pareto],
        frente_pareto_aptitud=eval_actual.aptitud_producto[idx_pareto],
        poblacion_final=eval_actual,
        frentes=frentes,
        distancias_hacinamiento=distancias,
        mejores_tres=mejores_tres,
        historial=historial,
        tiempo_ejecucion_s=t_fin - t_inicio,
        escala=escala,
    )
