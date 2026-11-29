"""Generación de tablas y análisis comparativo con baselines (luz continua y aleatorio).

Responsable: Persona B (Regla C13)
Requisitos:
- Tabla del mejor individuo por generación.
- Tabla detallada de al menos los tres mejores individuos.
- Comparación contra operación con luz continua y soluciones aleatorias.
- Exportación en DataFrame de pandas, CSV y formato Markdown.
- Sin métricas financieras ni costos (Regla C10).
"""
from pathlib import Path
from typing import Optional, Dict, Any, List, Union

import numpy as np
import pandas as pd

from src.ag.individuo import cargar_config_ag, generar_poblacion, crear_rng
from src.ag.aptitud import EvaluacionPoblacion, evaluar_poblacion, EscalaNormalizacion
from src.ag.ag import ResultadoAG
from src.modelo.simulador import simular, ConfigSimulacion, NOMBRES_GENES, OBJETIVOS

RUTA_RESULTADOS = Path(__file__).resolve().parents[2] / "resultados"


def tabla_historial_generaciones(resultado_ag: ResultadoAG) -> pd.DataFrame:
    """Genera un DataFrame con la evolución de métricas generación a generación."""
    filas = []
    for h in resultado_ag.historial:
        filas.append({
            "Generacion": h.generacion,
            "Mejor_Aptitud": h.mejor_aptitud,
            "Aptitud_Promedio": h.aptitud_promedio,
            "Individuos_Factibles": h.n_factibles,
            "Min_Violacion": h.min_violacion,
            "Tamano_Frente_Pareto": h.tamano_frente_pareto,
        })
    return pd.DataFrame(filas)


def tabla_mejores_tres(resultado_ag: ResultadoAG) -> pd.DataFrame:
    """Genera una tabla detallada de los 3 mejores individuos (genes, objetivos y aptitud)."""
    filas = []
    for item in resultado_ag.mejores_tres:
        fila = {
            "Criterio": item["criterio"],
            "Aptitud_Producto": item["aptitud_producto"],
            "Factible": item["factible"],
            "Violacion": item["violacion"],
            "Productividad_g_L_d": item["objetivos"]["productividad_biomasa"],
            "Energia_kWh_g": item["objetivos"]["energia_por_gramo"],
            "Eficiencia_CO2": item["objetivos"]["eficiencia_co2"],
            "Estres_Luminico": item["objetivos"]["estres_luminico"],
        }
        # Agregar los 12 genes
        for gen in NOMBRES_GENES:
            fila[gen] = item["genes"][gen]
        filas.append(fila)

    return pd.DataFrame(filas)


def evaluar_baseline_luz_continua(
    escenario: Dict[str, Any],
    config_ag: Optional[Dict[str, Any]] = None,
    config_sim: Optional[ConfigSimulacion] = None,
    escala: Optional[EscalaNormalizacion] = None,
) -> Dict[str, Any]:
    """Evalúa el plan de operación de referencia continua (luz constante las 24 h)."""
    if config_ag is None:
        config_ag = cargar_config_ag()

    base_cfg = config_ag.get("baselines", {}).get("luz_continua", {})
    genes_arr = np.array([float(base_cfg[g]) for g in NOMBRES_GENES], dtype=float)

    eval_res = evaluar_poblacion(
        genes_arr,
        escenario,
        config_ag=config_ag,
        config_sim=config_sim,
        escala=escala,
    )

    return {
        "estrategia": "Luz continua (Baseline Farges 2009)",
        "genes": {NOMBRES_GENES[k]: float(genes_arr[k]) for k in range(12)},
        "genes_arreglo": genes_arr,
        "objetivos": {OBJETIVOS[k]: float(eval_res.objetivos[0, k]) for k in range(4)},
        "objetivos_arreglo": eval_res.objetivos[0],
        "aptitud_producto": float(eval_res.aptitud_producto[0]),
        "violacion": float(eval_res.violacion[0]),
        "factible": bool(eval_res.factible[0]),
    }


def evaluar_baseline_aleatorio(
    escenario: Dict[str, Any],
    config_ag: Optional[Dict[str, Any]] = None,
    config_sim: Optional[ConfigSimulacion] = None,
    escala: Optional[EscalaNormalizacion] = None,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """Genera N planes aleatorios y evalúa su promedio y el mejor representativo."""
    if config_ag is None:
        config_ag = cargar_config_ag()
    if rng is None:
        rng = crear_rng(semilla=999, config_ag=config_ag)

    n_muestras = int(config_ag.get("baselines", {}).get("soluciones_aleatorias", {}).get("n_muestras", 100))
    pob_aleatoria = generar_poblacion(n_muestras, config_ag=config_ag, rng=rng)

    eval_res = evaluar_poblacion(
        pob_aleatoria,
        escenario,
        config_ag=config_ag,
        config_sim=config_sim,
        escala=escala,
    )

    # Identificar el mejor aleatorio por aptitud
    idx_mejor = int(np.argmax(eval_res.aptitud_producto))

    return {
        "estrategia": f"Mejor aleatorio ({n_muestras} muestras)",
        "genes": {NOMBRES_GENES[k]: float(pob_aleatoria[idx_mejor, k]) for k in range(12)},
        "genes_arreglo": pob_aleatoria[idx_mejor],
        "objetivos": {OBJETIVOS[k]: float(eval_res.objetivos[idx_mejor, k]) for k in range(4)},
        "objetivos_arreglo": eval_res.objetivos[idx_mejor],
        "aptitud_producto": float(eval_res.aptitud_producto[idx_mejor]),
        "violacion": float(eval_res.violacion[idx_mejor]),
        "factible": bool(eval_res.factible[idx_mejor]),
        "promedio_objetivos": {OBJETIVOS[k]: float(np.mean(eval_res.objetivos[:, k])) for k in range(4)},
        "promedio_aptitud": float(np.mean(eval_res.aptitud_producto)),
        "fraccion_factibles": float(np.mean(eval_res.factible)),
    }


def tabla_comparativa_baselines(
    resultado_ag: ResultadoAG,
    escenario: Dict[str, Any],
    config_ag: Optional[Dict[str, Any]] = None,
    config_sim: Optional[ConfigSimulacion] = None,
) -> pd.DataFrame:
    """Genera la tabla comparativa entre las soluciones optimizadas por el AG y los baselines."""
    if config_ag is None:
        config_ag = cargar_config_ag()

    base_luz = evaluar_baseline_luz_continua(
        escenario, config_ag=config_ag, config_sim=config_sim, escala=resultado_ag.escala
    )
    base_aleat = evaluar_baseline_aleatorio(
        escenario, config_ag=config_ag, config_sim=config_sim, escala=resultado_ag.escala
    )

    filas = []

    # 1. Tres mejores individuos del AG
    for item in resultado_ag.mejores_tres:
        filas.append({
            "Estrategia": f"AG: {item['criterio']}",
            "Productividad_g_L_d": item["objetivos"]["productividad_biomasa"],
            "Energia_kWh_g": item["objetivos"]["energia_por_gramo"],
            "Eficiencia_CO2_%": item["objetivos"]["eficiencia_co2"] * 100.0,
            "Estres_Luminico": item["objetivos"]["estres_luminico"],
            "Aptitud_Producto": item["aptitud_producto"],
            "Violacion": item["violacion"],
            "Factible": "Sí" if item["factible"] else "No",
        })

    # 2. Baseline luz continua
    filas.append({
        "Estrategia": base_luz["estrategia"],
        "Productividad_g_L_d": base_luz["objetivos"]["productividad_biomasa"],
        "Energia_kWh_g": base_luz["objetivos"]["energia_por_gramo"],
        "Eficiencia_CO2_%": base_luz["objetivos"]["eficiencia_co2"] * 100.0,
        "Estres_Luminico": base_luz["objetivos"]["estres_luminico"],
        "Aptitud_Producto": base_luz["aptitud_producto"],
        "Violacion": base_luz["violacion"],
        "Factible": "Sí" if base_luz["factible"] else "No",
    })

    # 3. Baseline aleatorio (mejor)
    filas.append({
        "Estrategia": base_aleat["estrategia"],
        "Productividad_g_L_d": base_aleat["objetivos"]["productividad_biomasa"],
        "Energia_kWh_g": base_aleat["objetivos"]["energia_por_gramo"],
        "Eficiencia_CO2_%": base_aleat["objetivos"]["eficiencia_co2"] * 100.0,
        "Estres_Luminico": base_aleat["objetivos"]["estres_luminico"],
        "Aptitud_Producto": base_aleat["aptitud_producto"],
        "Violacion": base_aleat["violacion"],
        "Factible": "Sí" if base_aleat["factible"] else "No",
    })

    return pd.DataFrame(filas)


def dataframe_a_markdown(df: pd.DataFrame) -> str:
    """Convierte un DataFrame a formato tabla Markdown sin requerir 'tabulate' (Regla C11)."""
    headers = [str(c) for c in df.columns]
    filas = []
    for _, row in df.iterrows():
        fila_str = []
        for val in row:
            if isinstance(val, (float, np.floating)):
                fila_str.append(f"{val:.4f}")
            else:
                fila_str.append(str(val))
        filas.append(fila_str)

    anchos = [len(h) for h in headers]
    for fila in filas:
        for i, val in enumerate(fila):
            anchos[i] = max(anchos[i], len(val))

    linea_header = "| " + " | ".join(h.ljust(anchos[i]) for i, h in enumerate(headers)) + " |"
    linea_sep = "|-" + "-|-".join("-" * anchos[i] for i in range(len(headers))) + "-|"
    lineas_datos = [
        "| " + " | ".join(val.ljust(anchos[i]) for i, val in enumerate(fila)) + " |"
        for fila in filas
    ]
    return "\n".join([linea_header, linea_sep] + lineas_datos)


def guardar_tablas(
    resultado_ag: ResultadoAG,
    escenario: Dict[str, Any],
    directorio: Optional[Union[str, Path]] = None,
    config_ag: Optional[Dict[str, Any]] = None,
    config_sim: Optional[ConfigSimulacion] = None,
) -> Dict[str, Path]:
    """Guarda las tres tablas en CSV y Markdown dentro de resultados/."""
    dir_salida = Path(directorio) if directorio is not None else RUTA_RESULTADOS
    dir_salida.mkdir(parents=True, exist_ok=True)

    df_hist = tabla_historial_generaciones(resultado_ag)
    df_mejores = tabla_mejores_tres(resultado_ag)
    df_comp = tabla_comparativa_baselines(resultado_ag, escenario, config_ag=config_ag, config_sim=config_sim)

    rutas = {
        "historial_csv": dir_salida / "tabla_historial_generaciones.csv",
        "historial_md": dir_salida / "tabla_historial_generaciones.md",
        "mejores_tres_csv": dir_salida / "tabla_mejores_tres.csv",
        "mejores_tres_md": dir_salida / "tabla_mejores_tres.md",
        "comparativa_csv": dir_salida / "tabla_comparativa_baselines.csv",
        "comparativa_md": dir_salida / "tabla_comparativa_baselines.md",
    }

    df_hist.to_csv(rutas["historial_csv"], index=False)
    with open(rutas["historial_md"], "w", encoding="utf-8") as f:
        f.write("# Historial de Optimización por Generación\n\n")
        f.write(dataframe_a_markdown(df_hist) + "\n")

    df_mejores.to_csv(rutas["mejores_tres_csv"], index=False)
    with open(rutas["mejores_tres_md"], "w", encoding="utf-8") as f:
        f.write("# Detalle de los Tres Mejores Individuos Seleccionados\n\n")
        f.write(dataframe_a_markdown(df_mejores) + "\n")

    df_comp.to_csv(rutas["comparativa_csv"], index=False)
    with open(rutas["comparativa_md"], "w", encoding="utf-8") as f:
        f.write("# Tabla Comparativa: SpiruLux AG vs. Baselines de Referencia\n\n")
        f.write(dataframe_a_markdown(df_comp) + "\n")

    return rutas
