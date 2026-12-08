"""Cálculo de la aptitud en producto y evaluación de poblaciones.

La aptitud combina los 4 objetivos normalizados a rangos positivos:
- Producto de los 4 términos normalizados.
- Minimizaciones expresadas como inversos balanceados (10 / z).
- Parámetro epsilon > 0 para evitar divisiones entre cero.
- Análisis de rango de cada objetivo (EscalaNormalizacion).
"""
from dataclasses import dataclass
from typing import Optional, Dict, Any, Union, Tuple

import numpy as np

from src.ag.individuo import cargar_config_ag, generar_poblacion, crear_rng, validar_genes
from src.ag.restricciones import calcular_violacion_total, es_factible, TOL_FACTIBILIDAD
from src.modelo.simulador import simular, ConfigSimulacion, ResultadoSimulacion, OBJETIVOS


@dataclass(frozen=True)
class EscalaNormalizacion:
    """Rangos mínimos y máximos de los 4 objetivos para normalización."""
    minimos: np.ndarray   # forma (4,)
    maximos: np.ndarray   # forma (4,)

    def __post_init__(self):
        min_arr = np.asarray(self.minimos, dtype=float)
        max_arr = np.asarray(self.maximos, dtype=float)
        if min_arr.shape != (4,) or max_arr.shape != (4,):
            raise ValueError("Las escalas de normalización deben tener forma (4,)")
        if np.any(min_arr >= max_arr):
            raise ValueError("Cada mínimo debe ser estrictamente menor que su máximo correspondiente")


@dataclass
class EvaluacionPoblacion:
    """Resultado estructurado de evaluar una población completa con el simulador."""
    genes: np.ndarray                  # (N, 12)
    objetivos: np.ndarray              # (N, 4) en orden OBJETIVOS
    violacion: np.ndarray              # (N,) violación total
    aptitud_producto: np.ndarray       # (N,) aptitud escalar en producto
    factible: np.ndarray               # (N,) booleanos
    resultado_simulacion: ResultadoSimulacion
    escala: EscalaNormalizacion


def estimar_rangos_normalizacion(
    escenario: Dict[str, Any],
    config_ag: Optional[Dict[str, Any]] = None,
    config_sim: Optional[ConfigSimulacion] = None,
    n_muestras: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> EscalaNormalizacion:
    """Estima los rangos [min, max] de cada objetivo a partir de una muestra aleatoria inicial.

    Garantiza que max > min añadiendo un margen de seguridad para evitar divisiones problemáticas.
    """
    if config_ag is None:
        config_ag = cargar_config_ag()
    if n_muestras is None:
        n_muestras = int(config_ag.get("aptitud", {}).get("n_muestras_normalizacion", 200))
    if rng is None:
        rng = crear_rng(config_ag=config_ag)

    # Generar y evaluar muestra representativa
    pob_muestra = generar_poblacion(n_muestras, config_ag=config_ag, rng=rng)
    r = simular(pob_muestra, escenario, config=config_sim)
    matriz_obj = r.a_matriz()

    minimos = np.min(matriz_obj, axis=0)
    maximos = np.max(matriz_obj, axis=0)

    # Margen de seguridad del 10% del rango para evitar valores idénticos o fuera de rango
    delta = np.maximum(maximos - minimos, 1e-4) * 0.1
    minimos_seguros = np.maximum(0.0, minimos - delta)
    maximos_seguros = maximos + delta

    return EscalaNormalizacion(minimos=minimos_seguros, maximos=maximos_seguros)


def calcular_terminos_normalizados(
    objetivos: np.ndarray,
    escala: EscalaNormalizacion,
    epsilon: float = 1e-6,
) -> np.ndarray:
    """Devuelve la matriz (N, 4) de términos de aptitud, cada uno en [1, 10].

    Con z = 1 + 9 * fracción normalizada (fracción en [0, 1]):

    - maximizar -> z, que crece con el objetivo;
    - minimizar -> 10 / (z + epsilon), que decrece con el objetivo.

    Ambos términos cubren el mismo intervalo [1, 10] (salvo el epsilon del
    denominador), de modo que mejorar cualquier objetivo mejora la aptitud.
    """
    obj = np.atleast_2d(np.asarray(objetivos, dtype=float))
    if obj.shape[-1] != 4:
        raise ValueError(f"Se esperaban 4 objetivos, llegaron {obj.shape[-1]}")

    rango = escala.maximos - escala.minimos + epsilon
    fraccion = np.clip((obj - escala.minimos) / rango, 0.0, 1.0)
    z = 1.0 + 9.0 * fraccion

    terminos = np.empty_like(z)
    terminos[:, 0] = z[:, 0]                    # productividad (maximizar)
    terminos[:, 1] = 10.0 / (z[:, 1] + epsilon) # energía por gramo (minimizar)
    terminos[:, 2] = z[:, 2]                    # eficiencia CO2 (maximizar)
    terminos[:, 3] = 10.0 / (z[:, 3] + epsilon) # estrés lumínico (minimizar)
    return terminos


def calcular_aptitud_producto(
    objetivos: np.ndarray,
    violacion: Union[float, np.ndarray],
    escala: EscalaNormalizacion,
    epsilon: float = 1e-6,
) -> np.ndarray:
    """Calcula la aptitud en producto de los términos normalizados de los 4 objetivos.

    Índices de objetivos:
    0: productividad_biomasa (maximizar) -> z0
    1: energia_por_gramo     (minimizar) -> 10 / (z1 + epsilon)
    2: eficiencia_co2        (maximizar) -> z2
    3: estres_luminico       (minimizar) -> 10 / (z3 + epsilon)

    donde zk = 1 + 9 * clip((obj_k - min_k) / (max_k - min_k + eps), 0, 1),
    de modo que zk y su inverso balanceado están en [1, 10].

    Las violaciones dentro de la tolerancia de factibilidad se consideran cero;
    el resto penaliza dividiendo entre (1 + v - tolerancia).
    """
    if epsilon <= 0:
        raise ValueError("epsilon debe ser estrictamente positivo")

    obj = np.atleast_2d(np.asarray(objetivos, dtype=float))
    if obj.shape[-1] != 4:
        raise ValueError(f"Se esperaban 4 objetivos, llegaron {obj.shape[-1]}")

    v = np.asarray(violacion, dtype=float)
    if v.ndim > 0 and v.size != obj.shape[0]:
        raise ValueError(
            f"La violación debe ser escalar o tener un valor por individuo ({obj.shape[0]}), "
            f"pero se recibió forma {v.shape}"
        )
    v = v.reshape(-1) if v.ndim > 0 else np.full(obj.shape[0], float(v))

    terminos = calcular_terminos_normalizados(obj, escala, epsilon=epsilon)
    
    aptitud_base = np.prod(terminos, axis=1)
    # Violaciones dentro de la tolerancia (p. ej. 5e-7) no penalizan.
    exceso = np.maximum(0.0, v - TOL_FACTIBILIDAD)
    aptitud_final = aptitud_base / (1.0 + exceso)

    if np.ndim(objetivos) == 1:
        return float(aptitud_final[0])
    return aptitud_final


def evaluar_poblacion(
    poblacion: np.ndarray,
    escenario: Dict[str, Any],
    config_ag: Optional[Dict[str, Any]] = None,
    config_sim: Optional[ConfigSimulacion] = None,
    escala: Optional[EscalaNormalizacion] = None,
) -> EvaluacionPoblacion:
    """Evalúa una población con el simulador y calcula violación total y aptitud en producto."""
    genes = validar_genes(poblacion)
    if config_ag is None:
        config_ag = cargar_config_ag()

    if escala is None:
        escala = estimar_rangos_normalizacion(escenario, config_ag=config_ag, config_sim=config_sim)

    # 1. Simulación física y biológica
    r_sim = simular(genes, escenario, config=config_sim)
    matriz_obj = r_sim.a_matriz()

    # 2. Violación total (simulador + dominio de genes si alguno quedó fuera)
    violacion_tot = calcular_violacion_total(r_sim.violacion, genes=genes, config_ag=config_ag)

    # 3. Aptitud en producto
    eps = float(config_ag.get("aptitud", {}).get("epsilon", 1e-6))
    aptitud = calcular_aptitud_producto(matriz_obj, violacion_tot, escala=escala, epsilon=eps)

    # 4. Factibilidad
    factibles = es_factible(violacion_tot)

    return EvaluacionPoblacion(
        genes=genes,
        objetivos=matriz_obj,
        violacion=violacion_tot,
        aptitud_producto=aptitud,
        factible=factibles,
        resultado_simulacion=r_sim,
        escala=escala,
    )
