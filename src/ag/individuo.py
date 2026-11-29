"""Manejo de configuración, límites y representación de individuos para el AG."""
import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, Union

import numpy as np

from src.modelo.simulador import NOMBRES_GENES

RUTA_CONFIG = Path(__file__).resolve().parents[2] / "config"
RUTA_AG_JSON = RUTA_CONFIG / "ag.json"

SECCIONES_REQUERIDAS = (
    "descripcion",
    "semilla",
    "algoritmo",
    "aptitud",
    "limites_genes",
    "modo_demo",
    "modo_completo",
    "baselines",
)


def _es_numero(valor: Any) -> bool:
    """Indica si el valor es numérico (int/float), excluyendo booleanos y no finitos."""
    if isinstance(valor, (bool, np.bool_)):
        return False
    if not isinstance(valor, (int, float, np.integer, np.floating)):
        return False
    return bool(np.isfinite(valor))


def validar_config_ag(datos: Dict[str, Any]) -> Dict[str, Any]:
    """Valida la estructura y coherencia física del archivo ag.json.

    Lanza ValueError si falta alguna sección, parámetro o si los límites
    no cumplen las restricciones del proyecto.
    """
    if not isinstance(datos, dict):
        raise ValueError("La configuración de AG debe ser un diccionario JSON")

    for seccion in SECCIONES_REQUERIDAS:
        if seccion not in datos:
            raise ValueError(f"Falta la sección requerida '{seccion}' en ag.json")

    # Validar semilla (los booleanos son subtipo de int en Python: se rechazan explícitamente)
    semilla = datos["semilla"]
    if isinstance(semilla, bool) or not isinstance(semilla, (int, np.integer)):
        raise ValueError("El parámetro 'semilla' debe ser un número entero (no booleano)")

    # Validar algoritmo: el tamaño de población y las generaciones se definen
    # únicamente en 'modo_demo' / 'modo_completo'.
    alg = datos["algoritmo"]
    if not isinstance(alg, dict):
        raise ValueError("La sección 'algoritmo' debe ser un objeto")
    for campo in ("probabilidad_cruce", "probabilidad_mutacion", "eta_cruce", "eta_mutacion"):
        if campo not in alg:
            raise ValueError(f"Falta el campo '{campo}' en la sección 'algoritmo'")
        if not _es_numero(alg[campo]):
            raise ValueError(
                f"El campo 'algoritmo.{campo}' debe ser un número, se recibió {type(alg[campo]).__name__}"
            )
        if alg[campo] <= 0:
            raise ValueError(f"El campo 'algoritmo.{campo}' debe ser mayor a cero")

    if not (0.0 < alg["probabilidad_cruce"] <= 1.0):
        raise ValueError("algoritmo.probabilidad_cruce debe estar en el intervalo (0, 1]")
    if not (0.0 < alg["probabilidad_mutacion"] <= 1.0):
        raise ValueError("algoritmo.probabilidad_mutacion debe estar en el intervalo (0, 1]")

    # Validar aptitud
    apt = datos["aptitud"]
    if not isinstance(apt, dict):
        raise ValueError("La sección 'aptitud' debe ser un objeto")
    for campo in ("epsilon", "n_muestras_normalizacion", "modo_escalar"):
        if campo not in apt:
            raise ValueError(f"Falta el campo '{campo}' en la sección 'aptitud'")
    if not _es_numero(apt["epsilon"]):
        raise ValueError(
            f"aptitud.epsilon debe ser un número, se recibió {type(apt['epsilon']).__name__}"
        )
    if apt["epsilon"] <= 0:
        raise ValueError("aptitud.epsilon debe ser estrictamente positivo")
    n_muestras = apt["n_muestras_normalizacion"]
    if isinstance(n_muestras, bool) or not isinstance(n_muestras, (int, np.integer)) or n_muestras <= 0:
        raise ValueError("aptitud.n_muestras_normalizacion debe ser un entero positivo")
    if not isinstance(apt["modo_escalar"], bool):
        raise ValueError("aptitud.modo_escalar debe ser un valor booleano")

    # Validar límites de los 12 genes
    limites = datos["limites_genes"]
    if not isinstance(limites, dict):
        raise ValueError("La sección 'limites_genes' debe ser un objeto")
    for gen in NOMBRES_GENES:
        if gen not in limites:
            raise ValueError(f"Falta la definición del gen '{gen}' en 'limites_genes'")
        p = limites[gen]
        if not isinstance(p, dict):
            raise ValueError(f"La definición del gen '{gen}' debe ser un objeto")
        for subcampo in ("min", "max", "unidad"):
            if subcampo not in p:
                raise ValueError(f"El gen '{gen}' no contiene el subcampo '{subcampo}'")
        for subcampo in ("min", "max"):
            if not _es_numero(p[subcampo]):
                raise ValueError(
                    f"El campo '{gen}.{subcampo}' debe ser un número (int o float), "
                    f"se recibió {type(p[subcampo]).__name__}"
                )
        g_min = float(p["min"])
        g_max = float(p["max"])
        if g_min < 0:
            raise ValueError(f"El límite inferior de '{gen}' no puede ser negativo ({g_min})")
        if g_min >= g_max:
            raise ValueError(f"Para '{gen}', el mínimo ({g_min}) debe ser menor que el máximo ({g_max})")

    # Espesor de cultivo no puede ser cero ni negativo
    if limites["espesor_cultivo"]["min"] <= 0:
        raise ValueError("El límite inferior de 'espesor_cultivo' debe ser estrictamente > 0")

    # Validar modos demo y completo
    for modo in ("modo_demo", "modo_completo"):
        cfg_modo = datos[modo]
        if not isinstance(cfg_modo, dict):
            raise ValueError(f"La sección '{modo}' debe ser un objeto")
        for c in ("tamano_poblacion", "generaciones"):
            valor = cfg_modo.get(c)
            if (isinstance(valor, bool) or not isinstance(valor, (int, np.integer)) or valor <= 0):
                raise ValueError(f"{modo}.{c} debe ser un entero positivo")

    if datos["modo_demo"]["generaciones"] > datos["modo_completo"]["generaciones"]:
        raise ValueError("modo_demo no debe tener más generaciones que modo_completo")

    # Validar baselines
    base = datos["baselines"]
    if not isinstance(base, dict):
        raise ValueError("La sección 'baselines' debe ser un objeto")
    if "luz_continua" not in base or "soluciones_aleatorias" not in base:
        raise ValueError("Faltan baselines requeridos ('luz_continua' o 'soluciones_aleatorias')")

    for gen in NOMBRES_GENES:
        if gen not in base["luz_continua"]:
            raise ValueError(f"Baseline 'luz_continua' no contiene el gen '{gen}'")

    n_base = base["soluciones_aleatorias"].get("n_muestras")
    if isinstance(n_base, bool) or not isinstance(n_base, (int, np.integer)) or n_base <= 0:
        raise ValueError("baselines.soluciones_aleatorias.n_muestras debe ser un entero positivo")

    return datos


def cargar_config_ag(ruta: Optional[Path] = None) -> Dict[str, Any]:
    """Carga y valida el archivo ag.json."""
    ruta_archivo = Path(ruta) if ruta is not None else RUTA_AG_JSON
    if not ruta_archivo.exists():
        raise FileNotFoundError(f"No se encontró el archivo de configuración en {ruta_archivo}")

    with open(ruta_archivo, "r", encoding="utf-8") as f:
        datos = json.load(f)

    return validar_config_ag(datos)


def obtener_limites(config_ag: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Retorna los límites inferiores y superiores como arreglos NumPy (12,) en el orden NOMBRES_GENES."""
    if config_ag is None:
        config_ag = cargar_config_ag()

    limites = config_ag["limites_genes"]
    lim_inf = np.array([float(limites[g]["min"]) for g in NOMBRES_GENES], dtype=float)
    lim_sup = np.array([float(limites[g]["max"]) for g in NOMBRES_GENES], dtype=float)
    return lim_inf, lim_sup


def crear_rng(semilla: Optional[int] = None, config_ag: Optional[Dict[str, Any]] = None) -> np.random.Generator:
    """Crea un generador de números aleatorios NumPy reproducible."""
    if semilla is None:
        if config_ag is None:
            config_ag = cargar_config_ag()
        semilla = int(config_ag.get("semilla", 42))
    return np.random.default_rng(semilla)


def validar_genes(genes: Union[np.ndarray, list, tuple]) -> np.ndarray:
    """Valida que los genes sean finitos, no negativos, con espesor > 0 y dimensión (..., 12).

    Retorna un arreglo NumPy de tipo float. Lanza ValueError ante violaciones.
    """
    g = np.asarray(genes, dtype=float)
    if g.ndim == 0 or g.shape[-1] != len(NOMBRES_GENES):
        raise ValueError(
            f"Se esperan {len(NOMBRES_GENES)} genes por individuo, pero se recibió una forma {g.shape}"
        )
    if not np.all(np.isfinite(g)):
        raise ValueError("Los genes deben ser números finitos (sin NaN ni Inf)")
    if np.any(g < 0):
        raise ValueError("Los genes no pueden ser negativos")

    # El gen de espesor de cultivo es el índice 8 (tras los 8 bloques de luz)
    idx_espesor = 8
    espesor = g[..., idx_espesor]
    if np.any(espesor <= 0):
        raise ValueError("El gen 'espesor_cultivo' debe ser estrictamente positivo")

    return g


def generar_individuo(
    config_ag: Optional[Dict[str, Any]] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Genera un único individuo (12,) con distribución uniforme dentro de los límites."""
    if config_ag is None:
        config_ag = cargar_config_ag()
    if rng is None:
        rng = crear_rng(config_ag=config_ag)

    lim_inf, lim_sup = obtener_limites(config_ag)
    return rng.uniform(lim_inf, lim_sup)


def generar_poblacion(
    n_individuos: int,
    config_ag: Optional[Dict[str, Any]] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Genera una población inicial de N individuos con forma (N, 12) dentro de los límites."""
    if n_individuos <= 0:
        raise ValueError("El tamaño de población 'n_individuos' debe ser mayor a cero")

    if config_ag is None:
        config_ag = cargar_config_ag()
    if rng is None:
        rng = crear_rng(config_ag=config_ag)

    lim_inf, lim_sup = obtener_limites(config_ag)
    return rng.uniform(lim_inf, lim_sup, size=(n_individuos, len(NOMBRES_GENES)))


def recortar_genes(
    genes: Union[np.ndarray, list, tuple],
    config_ag: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Recorta los valores de los genes para que permanezcan dentro de [lim_inf, lim_sup]."""
    g = np.asarray(genes, dtype=float)
    lim_inf, lim_sup = obtener_limites(config_ag)
    return np.clip(g, lim_inf, lim_sup)


def genes_en_dominio(
    genes: Union[np.ndarray, list, tuple],
    config_ag: Optional[Dict[str, Any]] = None,
    tol: float = 1e-9,
) -> np.ndarray:
    """Retorna un arreglo booleano indicando si cada individuo está dentro de sus límites."""
    g = np.asarray(genes, dtype=float)
    lim_inf, lim_sup = obtener_limites(config_ag)
    cumple_inf = g >= (lim_inf - tol)
    cumple_sup = g <= (lim_sup + tol)
    en_rango = cumple_inf & cumple_sup
    if g.ndim == 1:
        return np.all(en_rango)
    return np.all(en_rango, axis=-1)
