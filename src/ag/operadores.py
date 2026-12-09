"""Operadores genéticos para variables reales: selección, cruce SBX y mutación polinomial.

Los operadores son deterministas cuando se usa la semilla de la configuración
y respetan las cotas de los 12 genes.
"""
from typing import Optional, Dict, Any, Tuple, Union

import numpy as np

from src.ag.individuo import cargar_config_ag, obtener_limites, crear_rng, recortar_genes
from src.ag.restricciones import domina_con_restricciones, DIRECCIONES_OBJETIVOS


def cruce_sbx(
    padre1: np.ndarray,
    padre2: np.ndarray,
    lim_inf: np.ndarray,
    lim_sup: np.ndarray,
    probabilidad_cruce: float = 0.9,
    eta_cruce: float = 15.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Cruce binario simulado (Simulated Binary Crossover - SBX) para variables reales.

    Genera dos hijos que respetan estrictamente [lim_inf, lim_sup].
    """
    if rng is None:
        rng = crear_rng()

    p1 = np.asarray(padre1, dtype=float)
    p2 = np.asarray(padre2, dtype=float)

    if rng.random() > probabilidad_cruce:
        return np.copy(p1), np.copy(p2)

    hijo1 = np.empty_like(p1)
    hijo2 = np.empty_like(p2)

    for i in range(len(p1)):
        # Si los padres son prácticamente iguales en este gen, no hay cruce en esta coordenada
        if abs(p1[i] - p2[i]) < 1e-12:
            hijo1[i] = p1[i]
            hijo2[i] = p2[i]
            continue

        y1 = min(p1[i], p2[i])
        y2 = max(p1[i], p2[i])
        yl = lim_inf[i]
        yu = lim_sup[i]

        u = rng.random()

        # Cálculo de beta con cotas para hijo 1
        beta = 1.0 + (2.0 * (y1 - yl) / (y2 - y1))
        alpha = 2.0 - beta ** (-(eta_cruce + 1.0))
        if u <= (1.0 / alpha):
            beta_q = (u * alpha) ** (1.0 / (eta_cruce + 1.0))
        else:
            beta_q = (1.0 / (2.0 - u * alpha)) ** (1.0 / (eta_cruce + 1.0))

        c1 = 0.5 * ((y1 + y2) - beta_q * (y2 - y1))

        # Cálculo de beta con cotas para hijo 2
        beta = 1.0 + (2.0 * (yu - y2) / (y2 - y1))
        alpha = 2.0 - beta ** (-(eta_cruce + 1.0))
        if u <= (1.0 / alpha):
            beta_q = (u * alpha) ** (1.0 / (eta_cruce + 1.0))
        else:
            beta_q = (1.0 / (2.0 - u * alpha)) ** (1.0 / (eta_cruce + 1.0))

        c2 = 0.5 * ((y1 + y2) + beta_q * (y2 - y1))

        # Si el orden original era inverso, reasignar correspondencia
        if rng.random() <= 0.5:
            hijo1[i] = c2
            hijo2[i] = c1
        else:
            hijo1[i] = c1
            hijo2[i] = c2

    # Asegurar cotas exactas
    return np.clip(hijo1, lim_inf, lim_sup), np.clip(hijo2, lim_inf, lim_sup)


def mutacion_polinomial(
    individuo: np.ndarray,
    lim_inf: np.ndarray,
    lim_sup: np.ndarray,
    probabilidad_mutacion: float = 0.08333333333333333,
    eta_mutacion: float = 20.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Mutación polinomial acotada (Polynomial Mutation) para variables reales."""
    if rng is None:
        rng = crear_rng()

    ind = np.copy(individuo)
    #rango = lim_sup - lim_inf

    for i in range(len(ind)):
        if rng.random() <= probabilidad_mutacion:
            y = ind[i]
            yl = lim_inf[i]
            yu = lim_sup[i]

            if yu <= yl:
                ind[i] = yl
                continue

            delta1 = float(np.clip((y - yl) / (yu - yl), 0.0, 1.0))
            delta2 = float(np.clip((yu - y) / (yu - yl), 0.0, 1.0))

            u = rng.random()
            mut_pow = 1.0 / (eta_mutacion + 1.0)

            if u <= 0.5:
                xy = 1.0 - delta1
                val = max(0.0, 2.0 * u + (1.0 - 2.0 * u) * (xy ** (eta_mutacion + 1.0)))
                delta_q = (val ** mut_pow) - 1.0
            else:
                xy = 1.0 - delta2
                val = max(0.0, 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * (xy ** (eta_mutacion + 1.0)))
                delta_q = 1.0 - (val ** mut_pow)

            y_mut = y + delta_q * (yu - yl)
            ind[i] = np.clip(y_mut, yl, yu)

    return ind


def seleccion_torneo_binario(
    idx1: int,
    idx2: int,
    rangos_frente: np.ndarray,
    distancias_hacinamiento: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """Torneo binario basado en el operador de comparación abarrotada (Crowded Comparison Operator).

    1. El de menor rango de frente (frente de Pareto más óptimo) gana.
    2. Si pertenecen al mismo frente, gana el de mayor distancia de hacinamiento (más disperso).
    3. Si están empatados, desempata aleatoriamente.
    """
    if rng is None:
        rng = crear_rng()

    r1, r2 = rangos_frente[idx1], rangos_frente[idx2]
    if r1 < r2:
        return idx1
    if r2 < r1:
        return idx2

    d1, d2 = distancias_hacinamiento[idx1], distancias_hacinamiento[idx2]
    if d1 > d2:
        return idx1
    if d2 > d1:
        return idx2

    return idx1 if rng.random() < 0.5 else idx2


def seleccion_torneo_escalar(
    idx1: int,
    idx2: int,
    aptitudes: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """Torneo binario para modo escalar basado en la aptitud en producto (mayor es mejor)."""
    if rng is None:
        rng = crear_rng()

    a1, a2 = aptitudes[idx1], aptitudes[idx2]
    if a1 > a2:
        return idx1
    if a2 > a1:
        return idx2
    return idx1 if rng.random() < 0.5 else idx2


def generar_descendencia(
    poblacion_padres: np.ndarray,
    rangos_frente: Optional[np.ndarray] = None,
    distancias_hacinamiento: Optional[np.ndarray] = None,
    aptitudes: Optional[np.ndarray] = None,
    config_ag: Optional[Dict[str, Any]] = None,
    rng: Optional[np.random.Generator] = None,
    modo_escalar: bool = False,
) -> np.ndarray:
    """Genera una población de descendientes (hijos) del mismo tamaño que la población padre.

    Aplica selección por torneo binario, cruce SBX y mutación polinomial.

    La selección escalar (o la selección sin frentes) requiere un arreglo de
    aptitudes; si no se proporciona se lanza ValueError en lugar de fallar con
    un error de tipos.
    """
    if config_ag is None:
        config_ag = cargar_config_ag()
    if rng is None:
        rng = crear_rng(config_ag=config_ag)

    lim_inf, lim_sup = obtener_limites(config_ag)
    alg = config_ag.get("algoritmo", {})
    prob_cruce = float(alg.get("probabilidad_cruce", 0.9))
    prob_mut = float(alg.get("probabilidad_mutacion", 1.0 / len(lim_inf)))
    eta_cruce = float(alg.get("eta_cruce", 15.0))
    eta_mut = float(alg.get("eta_mutacion", 20.0))

    n = len(poblacion_padres)
    descendencia = []

    while len(descendencia) < n:
        # Seleccionar dos padres mediante torneo
        i1, i2 = rng.integers(0, n, size=2)
        j1, j2 = rng.integers(0, n, size=2)

        if modo_escalar or rangos_frente is None:
            if aptitudes is None:
                raise ValueError(
                    "La selección escalar requiere 'aptitudes' (un arreglo de aptitudes); "
                    "proporcione 'aptitudes' o use la selección por frentes con 'rangos_frente'"
                )
            p1_idx = seleccion_torneo_escalar(i1, i2, aptitudes, rng=rng)
            p2_idx = seleccion_torneo_escalar(j1, j2, aptitudes, rng=rng)
        else:
            p1_idx = seleccion_torneo_binario(i1, i2, rangos_frente, distancias_hacinamiento, rng=rng)
            p2_idx = seleccion_torneo_binario(j1, j2, rangos_frente, distancias_hacinamiento, rng=rng)

        p1 = poblacion_padres[p1_idx]
        p2 = poblacion_padres[p2_idx]

        # Cruce
        h1, h2 = cruce_sbx(p1, p2, lim_inf, lim_sup, prob_cruce, eta_cruce, rng=rng)

        # Mutación
        h1 = mutacion_polinomial(h1, lim_inf, lim_sup, prob_mut, eta_mut, rng=rng)
        h2 = mutacion_polinomial(h2, lim_inf, lim_sup, prob_mut, eta_mut, rng=rng)

        descendencia.append(h1)
        if len(descendencia) < n:
            descendencia.append(h2)

    return np.array(descendencia, dtype=float)
