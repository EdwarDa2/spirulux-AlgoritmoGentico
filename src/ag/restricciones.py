"""Manejo de restricciones y factibilidad para el Algoritmo Genético.

Restricciones consideradas:
- x_j en [min_j, max_j] para cada gen
- X(t) en [0.1, 2.5] g/L
- pH(t) en [8.5, 11.0]

El simulador entrega `r.violacion` (0 = factible; suma de excesos de biomasa y pH).
Se implementa la regla de dominancia restringida de Deb (2002) para NSGA-II.
"""
from typing import Optional, Tuple, Union, Dict, Any

import numpy as np

from src.ag.individuo import obtener_limites
from src.modelo.simulador import OBJETIVOS

# 1 para maximizar, -1 para minimizar
# ("productividad_biomasa", "energia_por_gramo", "eficiencia_co2", "estres_luminico")
DIRECCIONES_OBJETIVOS = np.array([1, -1, 1, -1], dtype=int)

# Tolerancia única de factibilidad, compartida por dominancia, selección y penalización.
TOL_FACTIBILIDAD = 1e-6


def calcular_violacion_dominio(
    genes: Union[np.ndarray, list, tuple],
    config_ag: Optional[Dict[str, Any]] = None,
) -> Union[float, np.ndarray]:
    """Calcula la violación acumulada relativa respecto a los límites de los genes.

    Devuelve 0.0 si los genes están dentro de sus cotas. Si están fuera, calcula
    la suma normalizada de excesos inferiores y superiores.
    """
    g = np.asarray(genes, dtype=float)
    lim_inf, lim_sup = obtener_limites(config_ag)
    rango = lim_sup - lim_inf
    # Si un gen tiene cota inferior igual a la superior, no se puede normalizar
    # el exceso: se usa un rango de 1 para evitar divisiones por cero.
    rango = np.where(rango > 0.0, rango, 1.0)

    # Excesos inferiores y superiores normalizados
    exceso_inf = np.maximum(0.0, (lim_inf - g) / rango)
    exceso_sup = np.maximum(0.0, (g - lim_sup) / rango)
    viol = exceso_inf + exceso_sup

    if g.ndim == 1:
        return float(np.sum(viol))
    return np.sum(viol, axis=-1)


def es_factible(
    violacion: Union[float, np.ndarray],
    tol: float = TOL_FACTIBILIDAD,
) -> Union[bool, np.ndarray]:
    """Indica si una solución (o conjunto de soluciones) es factible (violación <= tol)."""
    v = np.asarray(violacion, dtype=float)
    resultado = v <= tol
    if v.ndim == 0:
        return bool(resultado)
    return resultado


def calcular_violacion_total(
    violacion_simulador: Union[float, np.ndarray],
    genes: Optional[Union[np.ndarray, list, tuple]] = None,
    config_ag: Optional[Dict[str, Any]] = None,
) -> Union[float, np.ndarray]:
    """Suma la violación biológica/química del simulador y la violación de dominio de genes."""
    v_sim = np.asarray(violacion_simulador, dtype=float)
    if genes is not None:
        v_dom = calcular_violacion_dominio(genes, config_ag)
        v_tot = v_sim + v_dom
    else:
        v_tot = v_sim

    if v_tot.ndim == 0:
        return float(v_tot)
    return v_tot


def domina_con_restricciones(
    obj_a: np.ndarray,
    viol_a: float,
    obj_b: np.ndarray,
    viol_b: float,
    direcciones: Optional[np.ndarray] = None,
    tol: float = TOL_FACTIBILIDAD,
) -> bool:
    """Aplica la regla de dominancia con restricciones de Deb (2002):

    Un individuo 'a' domina a un individuo 'b' (a ≺ b) si:
    1. 'a' es factible y 'b' es infactible.
    2. Ambos son infactibles, pero 'a' tiene menor violación global: viol_a < viol_b.
    3. Ambos son factibles y 'a' domina a 'b' según Pareto en todos los objetivos.
    """
    if direcciones is None:
        direcciones = DIRECCIONES_OBJETIVOS

    factible_a = viol_a <= tol
    factible_b = viol_b <= tol

    # Caso 1: uno factible y otro no
    if factible_a and not factible_b:
        return True
    if not factible_a and factible_b:
        return False

    # Caso 2: ambos infactibles
    if not factible_a and not factible_b:
        return (viol_a < viol_b - tol)

    # Caso 3: ambos factibles -> Dominancia de Pareto tradicional
    # Convertir a maximización multiplicando por la dirección (+1 o -1)
    ya = np.asarray(obj_a, dtype=float) * direcciones
    yb = np.asarray(obj_b, dtype=float) * direcciones

    al_menos_tan_bueno = np.all(ya >= yb - tol)
    estrictamente_mejor = np.any(ya > yb + tol)

    return bool(al_menos_tan_bueno and estrictamente_mejor)


def clasificar_factibilidad(
    violacion: Union[float, np.ndarray],
    tol: float = TOL_FACTIBILIDAD,
) -> Tuple[np.ndarray, np.ndarray]:
    """Retorna los índices de individuos factibles e infactibles."""
    v = np.atleast_1d(np.asarray(violacion, dtype=float))
    mascara_factible = v <= tol
    idx_factibles = np.where(mascara_factible)[0]
    idx_infactibles = np.where(~mascara_factible)[0]
    return idx_factibles, idx_infactibles
