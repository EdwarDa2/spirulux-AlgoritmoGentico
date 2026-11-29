"""Generación de gráficas 2D para análisis de resultados del Algoritmo Genético.

Responsable: Persona B (Regla C13)
Requisitos:
- Gráfica de evolución de la aptitud por generación.
- Proyecciones 2D del frente de Pareto (Regla R5: sin vista 3D).
- Perfil de luz en bloques de 3 h comparado con baseline continuo.
- Series temporales dinámicas (biomasa, pH, DIC, potencia LED).
- Sin métricas financieras ni costos (Regla C10).
"""
from pathlib import Path
from typing import Optional, Dict, Any, Union

import matplotlib
matplotlib.use("Agg")  # Backend no interactivo para pruebas y CLI
import matplotlib.pyplot as plt
import numpy as np

from src.ag.ag import ResultadoAG
from src.modelo.simulador import simular, ConfigSimulacion, NOMBRES_GENES, OBJETIVOS

RUTA_RESULTADOS = Path(__file__).resolve().parents[2] / "resultados"


def graficar_evolucion_aptitud(
    resultado_ag: ResultadoAG,
    ruta_salida: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Gráfica de la evolución de la mejor aptitud y aptitud promedio por generación."""
    gens = [h.generacion for h in resultado_ag.historial]
    mejor = [h.mejor_aptitud for h in resultado_ag.historial]
    prom = [h.aptitud_promedio for h in resultado_ag.historial]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(gens, mejor, marker="o", color="#1b9e77", label="Mejor individuo", linewidth=2)
    ax.plot(gens, prom, marker="s", linestyle="--", color="#d95f02", label="Promedio población", linewidth=1.5)

    ax.set_title("Evolución de la Aptitud Multiobjetivo (Fórmula en Producto)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Generación", fontsize=11)
    ax.set_ylabel("Aptitud (mayor es mejor)", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=True)
    fig.tight_layout()

    if ruta_salida is not None:
        p = Path(ruta_salida)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=150)

    return fig


def graficar_frente_pareto_2d(
    resultado_ag: ResultadoAG,
    ruta_salida: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Proyecciones en 2D del Frente de Pareto entre pares de objetivos (sin 3D, R5)."""
    obj = resultado_ag.frente_pareto_objetivos

    prod = obj[:, 0]
    energia = obj[:, 1]
    co2 = obj[:, 2] * 100.0  # en %
    estres = obj[:, 3]

    fig, axs = plt.subplots(2, 2, figsize=(11, 9))

    # 1. Productividad vs. Energía por gramo
    axs[0, 0].scatter(energia, prod, color="#2b83ba", alpha=0.7, edgecolors="k", s=45, label="Frente Pareto")
    axs[0, 0].set_xlabel("Energía total (kWh g⁻¹)", fontsize=10)
    axs[0, 0].set_ylabel("Productividad (g L⁻¹ d⁻¹)", fontsize=10)
    axs[0, 0].set_title("Productividad vs. Consumo Energético", fontsize=11, fontweight="bold")
    axs[0, 0].grid(True, linestyle=":", alpha=0.5)

    # 2. Productividad vs. Eficiencia CO2
    axs[0, 1].scatter(co2, prod, color="#abdda4", alpha=0.8, edgecolors="k", s=45)
    axs[0, 1].set_xlabel("Eficiencia de CO₂ (%)", fontsize=10)
    axs[0, 1].set_ylabel("Productividad (g L⁻¹ d⁻¹)", fontsize=10)
    axs[0, 1].set_title("Productividad vs. Eficiencia de Carbono", fontsize=11, fontweight="bold")
    axs[0, 1].grid(True, linestyle=":", alpha=0.5)

    # 3. Energía por gramo vs. Estrés lumínico
    axs[1, 0].scatter(estres, energia, color="#fdae61", alpha=0.8, edgecolors="k", s=45)
    axs[1, 0].set_xlabel("Estrés lumínico acumulado (µmol m⁻²)", fontsize=10)
    axs[1, 0].set_ylabel("Energía total (kWh g⁻¹)", fontsize=10)
    axs[1, 0].set_title("Energía vs. Estrés Lumínico", fontsize=11, fontweight="bold")
    axs[1, 0].grid(True, linestyle=":", alpha=0.5)

    # 4. Eficiencia CO2 vs. Estrés lumínico
    axs[1, 1].scatter(estres, co2, color="#d7191c", alpha=0.8, edgecolors="k", s=45)
    axs[1, 1].set_xlabel("Estrés lumínico acumulado (µmol m⁻²)", fontsize=10)
    axs[1, 1].set_ylabel("Eficiencia de CO₂ (%)", fontsize=10)
    axs[1, 1].set_title("Eficiencia CO₂ vs. Estrés Lumínico", fontsize=11, fontweight="bold")
    axs[1, 1].grid(True, linestyle=":", alpha=0.5)

    # Resaltar los 3 mejores individuos en cada proyección
    colores_mejores = ["#e41a1c", "#377eb8", "#4daf4a"]
    for i, m in enumerate(resultado_ag.mejores_tres):
        m_obj = m["objetivos"]
        p_val = m_obj["productividad_biomasa"]
        e_val = m_obj["energia_por_gramo"]
        c_val = m_obj["eficiencia_co2"] * 100.0
        s_val = m_obj["estres_luminico"]
        c = colores_mejores[i % len(colores_mejores)]

        axs[0, 0].scatter([e_val], [p_val], color=c, marker="*", s=160, edgecolors="k", zorder=5)
        axs[0, 1].scatter([c_val], [p_val], color=c, marker="*", s=160, edgecolors="k", zorder=5)
        axs[1, 0].scatter([s_val], [e_val], color=c, marker="*", s=160, edgecolors="k", zorder=5)
        axs[1, 1].scatter([s_val], [c_val], color=c, marker="*", s=160, edgecolors="k", zorder=5, label=f"★ {m['criterio']}")

    axs[1, 1].legend(loc="upper right", fontsize=8, framealpha=0.9)
    fig.suptitle("Frente de Pareto 2D — SpiruLux NSGA-II", fontsize=14, fontweight="bold")
    fig.tight_layout()

    if ruta_salida is not None:
        p = Path(ruta_salida)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=150)

    return fig


def graficar_perfil_luz(
    resultado_ag: ResultadoAG,
    ruta_salida: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Compara los perfiles de 8 bloques de 3 h de los mejores individuos contra baseline continuo."""
    horas = np.arange(0, 25, 3)  # [0, 3, 6, 9, 12, 15, 18, 21, 24]

    fig, ax = plt.subplots(figsize=(9, 5))

    # Baseline constante (135 umol/m2/s de Farges 2009)
    ax.axhline(135.0, color="gray", linestyle="--", linewidth=1.5, label="Baseline Farges (135 µmol m⁻² s⁻¹)")

    estilos = [
        ("#e41a1c", "-", "o"),
        ("#377eb8", "-.", "s"),
        ("#4daf4a", ":", "^"),
    ]

    for i, m in enumerate(resultado_ag.mejores_tres):
        valores_bloques = [m["genes"][f"luz_bloque_{k}"] for k in range(1, 9)]
        # Repetir último valor para escalón hasta hora 24
        valores_grafica = valores_bloques + [valores_bloques[-1]]
        color, estilo, marcador = estilos[i % len(estilos)]

        ax.step(
            horas,
            valores_grafica,
            where="post",
            color=color,
            linestyle=estilo,
            linewidth=2,
            marker=marcador,
            label=f"{m['criterio']}",
        )

    ax.set_title("Perfiles Diarios de Iluminación Optimizados (8 franjas de 3 h)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Hora del día (00:00 - 24:00 h)", fontsize=11)
    ax.set_ylabel("Densidad de flujo de fotones (µmol m⁻² s⁻¹)", fontsize=11)
    ax.set_xticks(horas)
    ax.set_xlim(0, 24)
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()

    if ruta_salida is not None:
        p = Path(ruta_salida)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=150)

    return fig


def graficar_series_temporales(
    genes_individuo: np.ndarray,
    escenario: Dict[str, Any],
    ruta_salida: Optional[Union[str, Path]] = None,
    config_sim: Optional[ConfigSimulacion] = None,
    etiqueta: str = "Mejor Individuo",
) -> plt.Figure:
    """Genera las curvas dinámicas temporales llamando a simular(..., series=True)."""
    if config_sim is None:
        config_sim = ConfigSimulacion()

    # Simular con extracción de series temporales
    res = simular(genes_individuo, escenario, config=config_sim, series=True)
    series = res.series

    t = series["tiempo_h"]
    biomasa = series["biomasa"][0]
    ph = series["ph"][0]
    dic = series["dic"][0]
    potencia = series["potencia_led_w"][0]

    fig, axs = plt.subplots(2, 2, figsize=(11, 8))

    # 1. Biomasa en el tiempo con límites X_min y X_max
    axs[0, 0].plot(t, biomasa, color="#1b9e77", linewidth=2, label="Biomasa seca X")
    axs[0, 0].axhline(config_sim.X_min, color="r", linestyle="--", alpha=0.7, label=f"X_min ({config_sim.X_min} g/L)")
    axs[0, 0].axhline(config_sim.X_max, color="k", linestyle="--", alpha=0.7, label=f"X_max ({config_sim.X_max} g/L)")
    axs[0, 0].set_xlabel("Tiempo simulado (horas)", fontsize=10)
    axs[0, 0].set_ylabel("Biomasa (g L⁻¹)", fontsize=10)
    axs[0, 0].set_title("Evolución de la Biomasa Cosechada", fontsize=11, fontweight="bold")
    axs[0, 0].grid(True, linestyle=":", alpha=0.5)
    axs[0, 0].legend(fontsize=8)

    # 2. pH con límites [8.5, 11.0]
    axs[0, 1].plot(t, ph, color="#7570b3", linewidth=2, label="pH dinámico")
    axs[0, 1].axhline(config_sim.pH_min, color="r", linestyle="--", alpha=0.7, label=f"pH_min ({config_sim.pH_min})")
    axs[0, 1].axhline(config_sim.pH_max, color="r", linestyle="--", alpha=0.7, label=f"pH_max ({config_sim.pH_max})")
    axs[0, 1].set_xlabel("Tiempo simulado (horas)", fontsize=10)
    axs[0, 1].set_ylabel("pH", fontsize=10)
    axs[0, 1].set_title("Dinámica del pH del Medio", fontsize=11, fontweight="bold")
    axs[0, 1].grid(True, linestyle=":", alpha=0.5)
    axs[0, 1].legend(fontsize=8)

    # 3. Carbono Inorgánico Disuelto (DIC)
    axs[1, 0].plot(t, dic, color="#d95f02", linewidth=2, label="DIC disuelto")
    axs[1, 0].set_xlabel("Tiempo simulado (horas)", fontsize=10)
    axs[1, 0].set_ylabel("DIC (mol C L⁻¹)", fontsize=10)
    axs[1, 0].set_title("Balance de Carbono Inorgánico Disuelto", fontsize=11, fontweight="bold")
    axs[1, 0].grid(True, linestyle=":", alpha=0.5)
    axs[1, 0].legend(fontsize=8)

    # 4. Potencia del LED
    axs[1, 1].plot(t, potencia, color="#e7298a", linewidth=1.5, label="Potencia eléctrica LED")
    axs[1, 1].set_xlabel("Tiempo simulado (horas)", fontsize=10)
    axs[1, 1].set_ylabel("Potencia (W)", fontsize=10)
    axs[1, 1].set_title("Consumo Instantáneo del LED", fontsize=11, fontweight="bold")
    axs[1, 1].grid(True, linestyle=":", alpha=0.5)
    axs[1, 1].legend(fontsize=8)

    fig.suptitle(f"Dinámica del Fotobiorreactor — {etiqueta}", fontsize=13, fontweight="bold")
    fig.tight_layout()

    if ruta_salida is not None:
        p = Path(ruta_salida)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=150)

    return fig


def guardar_todas_las_graficas(
    resultado_ag: ResultadoAG,
    escenario: Dict[str, Any],
    directorio: Optional[Union[str, Path]] = None,
    config_sim: Optional[ConfigSimulacion] = None,
) -> Dict[str, Path]:
    """Genera y guarda todas las figuras 2D en disco."""
    dir_salida = Path(directorio) if directorio is not None else RUTA_RESULTADOS / "graficas"
    dir_salida.mkdir(parents=True, exist_ok=True)

    rutas = {
        "evolucion_aptitud": dir_salida / "evolucion_aptitud.png",
        "frente_pareto_2d": dir_salida / "frente_pareto_2d.png",
        "perfil_luz": dir_salida / "perfil_luz_optimizado.png",
        "series_temporales": dir_salida / "series_temporales_mejor.png",
    }

    fig_ev = graficar_evolucion_aptitud(resultado_ag, rutas["evolucion_aptitud"])
    plt.close(fig_ev)

    fig_pareto = graficar_frente_pareto_2d(resultado_ag, rutas["frente_pareto_2d"])
    plt.close(fig_pareto)

    fig_luz = graficar_perfil_luz(resultado_ag, rutas["perfil_luz"])
    plt.close(fig_luz)

    # Serie temporal del mejor individuo global
    genes_mejor = resultado_ag.mejores_tres[0]["genes_arreglo"]
    fig_series = graficar_series_temporales(
        genes_mejor, escenario, rutas["series_temporales"], config_sim=config_sim, etiqueta=resultado_ag.mejores_tres[0]["criterio"]
    )
    plt.close(fig_series)

    return rutas
