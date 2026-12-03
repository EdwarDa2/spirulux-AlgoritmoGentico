"""Análisis de sensibilidad uno a uno (OAT) de los parámetros provisionales.

Se varía un parámetro a la vez y se comparan los campos de `ResultadoSimulacion`
contra una simulación base. No es un análisis global ni una calibración: sirve
para decir cuánto importa cada supuesto y en qué dirección mueve los resultados
(decisiones D8 y A5).

Fuentes de los factores: F11 (kLa publicado de 0.0018 a 0.0755 s⁻¹ en 13
reactores, frente al 0.0087 usado), F9 (acople óptico estimado 0.33–0.41),
F10 (carbono en biomasa seca 32 ± 4 %, conflicto con 50.6 %), F2 (óptimo de
temperatura 34.7 °C) y las decisiones de diseño A5.
"""
import copy
from dataclasses import replace

import numpy as np

from .parametros import valor
from .simulador import ConfigSimulacion, simular

CAMPOS = (
    "productividad_biomasa", "energia_por_gramo", "eficiencia_co2",
    "estres_luminico", "ph_final", "violacion",
)

KLA_BASE = 0.0087
FACTORES_KLA = (0.21, 0.5, 2.0, 8.7)  # 0.00183 a 0.0757 s⁻¹, cubre el rango de F11
FRACCION_C_SECA = 0.32
FRACCION_C_ALT = 0.506                 # F1, base libre de cenizas
FACTORES_ACOPLE = (0.3, 0.4)           # F9 estima 0.33–0.41 en el montaje de Farges
FACTORES_CONFIG = {
    "T_C": (25.0, 40.0),
    "X_min": (0.05, 0.2),
    "biomasa_inicial": (0.1, 0.5),
    "area_m2": (0.05, 1.0),
}


def escenario_con_valor(escenario, seccion, nombre, valor_nuevo):
    """Copia el escenario y cambia un parámetro; no modifica el original."""
    copia = copy.deepcopy(escenario)
    if seccion not in copia or nombre not in copia[seccion]:
        raise ValueError(f"no existe el parámetro '{seccion}.{nombre}'")
    copia[seccion][nombre]["valor"] = float(valor_nuevo)
    return copia


def _filas(base, variada, etiqueta, valor_parametro, campos):
    filas = []
    for campo in campos:
        v0 = float(getattr(base, campo)[0])
        v1 = float(getattr(variada, campo)[0])
        filas.append({
            "parametro": etiqueta,
            "valor_parametro": valor_parametro,
            "campo": campo,
            "base": v0,
            "resultado": v1,
            "cambio_abs": v1 - v0,
            "cambio_rel": (v1 - v0) / abs(v0) if v0 != 0.0 else float("nan"),
        })
    return filas


def sensibilidad_parametro(genes, escenario, config, seccion, nombre, valores, campos=CAMPOS):
    """Varía `seccion.nombre` en `valores` y devuelve una fila por campo y valor."""
    base = simular(genes, escenario, config)
    filas = []
    for valor_nuevo in valores:
        esc_variado = escenario_con_valor(escenario, seccion, nombre, valor_nuevo)
        variada = simular(genes, esc_variado, config)
        filas.extend(_filas(base, variada, f"{seccion}.{nombre}",
                            valor_nuevo, campos))
    return filas


def sensibilidad_config(genes, escenario, config, nombre, valores, campos=CAMPOS):
    """Varía un campo de `ConfigSimulacion` (decisiones de diseño A5)."""
    if nombre not in ConfigSimulacion.__dataclass_fields__:
        raise ValueError(f"'{nombre}' no es un campo de ConfigSimulacion")
    base = simular(genes, escenario, config)
    filas = []
    for valor_nuevo in valores:
        variada = simular(genes, escenario, replace(config, **{nombre: valor_nuevo}))
        filas.extend(_filas(base, variada, f"config.{nombre}",
                            valor_nuevo, campos))
    return filas


def tabla_sensibilidad(genes, escenario, config=None):
    """Tabla completa de sensibilidad para un plan de operación dado."""
    cfg = config or ConfigSimulacion()
    filas = []
    filas += sensibilidad_parametro(
        genes, escenario, cfg, "gases", "kla_max",
        [KLA_BASE * f for f in FACTORES_KLA])
    filas += sensibilidad_parametro(
        genes, escenario, cfg, "carbono", "fraccion_carbono_biomasa_seca",
        [FRACCION_C_SECA, FRACCION_C_ALT])
    filas += sensibilidad_parametro(
        genes, escenario, cfg, "energia", "acople_optico",
        [valor(escenario, "energia", "acople_optico")] + list(FACTORES_ACOPLE))
    filas += sensibilidad_parametro(
        genes, escenario, cfg, "carbono", "K_TIC", [1e-4, 1e-2])
    for nombre, valores in FACTORES_CONFIG.items():
        filas += sensibilidad_config(genes, escenario, cfg, nombre, valores)
    return filas


def resumen(filas):
    """Resumen legible: cambio relativo máximo por parámetro y campo."""
    res = {}
    for fila in filas:
        clave = (fila["parametro"], fila["campo"])
        if np.isnan(fila["cambio_rel"]):
            continue
        magnitud = abs(fila["cambio_rel"])
        if clave not in res or magnitud > abs(res[clave]["cambio_rel"]):
            res[clave] = fila
    return res
