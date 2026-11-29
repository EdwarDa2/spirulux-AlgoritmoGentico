"""Generación de video resumen de la optimización del Algoritmo Genético.

Usa imageio e imageio-ffmpeg para producir un video animado (.mp4) de la evolución
de la aptitud y el frente de Pareto a lo largo de las generaciones. Si la escritura
falla, se elimina cualquier archivo parcial y se informa del error.
"""
from pathlib import Path
from typing import Optional, Dict, Any, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np

from src.ag.ag import ResultadoAG

RUTA_RESULTADOS = Path(__file__).resolve().parents[2] / "resultados"


def _renderizar_frame(
    historial: list,
    idx_actual: int,
    objetivos_frente: np.ndarray,
) -> np.ndarray:
    """Renderiza un único fotograma de la animación como arreglo de imagen RGB (H, W, 3)."""
    sub_hist = historial[: idx_actual + 1]
    gens = [h.generacion for h in sub_hist]
    mejor = [h.mejor_aptitud for h in sub_hist]
    prom = [h.aptitud_promedio for h in sub_hist]

    gen_actual = historial[idx_actual].generacion

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5), dpi=100)

    # Panel izquierdo: Curva de evolución hasta la generación actual
    ax1.plot(gens, mejor, color="#1b9e77", marker="o", markersize=4, label="Mejor individuo", linewidth=2)
    ax1.plot(gens, prom, color="#d95f02", linestyle="--", label="Promedio", linewidth=1.5)
    ax1.set_xlim(0, max(1, historial[-1].generacion))
    max_apt = max(h.mejor_aptitud for h in historial)
    ax1.set_ylim(0, max(1.0, max_apt * 1.15))
    ax1.set_xlabel("Generación", fontsize=10)
    ax1.set_ylabel("Aptitud (Fórmula Producto)", fontsize=10)
    ax1.set_title(f"Evolución de Aptitud (Gen {gen_actual})", fontsize=11, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=8)

    # Panel derecho: Frente de Pareto y dispersión
    prod = objetivos_frente[:, 0]
    energia = objetivos_frente[:, 1]
    ax2.scatter(energia, prod, color="#2b83ba", edgecolors="k", s=50, alpha=0.8, label="Frente Pareto")
    ax2.set_xlabel("Energía total (kWh g⁻¹)", fontsize=10)
    ax2.set_ylabel("Productividad (g L⁻¹ d⁻¹)", fontsize=10)
    ax2.set_title("Espacio de Objetivos (Trade-off)", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=8)

    fig.suptitle(f"SpiruLux — Optimización NSGA-II — Generación {gen_actual}", fontsize=12, fontweight="bold")
    fig.tight_layout()

    # Extraer buffer con un lienzo Agg explícito: el backend global puede ser
    # otro (Streamlit usa un lienzo sin buffer_rgba) y fig.canvas no sirve.
    lienzo = FigureCanvasAgg(fig)
    lienzo.draw()
    rgba_buffer = np.asarray(lienzo.buffer_rgba())
    rgb_frame = rgba_buffer[:, :, :3].copy()

    plt.close(fig)
    return rgb_frame


def generar_video_resumen(
    resultado_ag: ResultadoAG,
    ruta_salida: Optional[Union[str, Path]] = None,
    fps: int = 4,
) -> Path:
    """Genera el archivo de video solicitado con el proceso de optimización.

    El formato se deduce de la extensión de ``ruta_salida``. No se cambia el
    formato de forma silenciosa: si falla la escritura, se retira el archivo
    parcial y se lanza ``RuntimeError`` con el detalle.
    """
    import imageio.v2 as imageio

    if ruta_salida is None:
        p_salida = RUTA_RESULTADOS / "video_resumen_optimizacion.mp4"
    else:
        p_salida = Path(ruta_salida)

    p_salida.parent.mkdir(parents=True, exist_ok=True)

    historial = resultado_ag.historial
    obj_frente = resultado_ag.frente_pareto_objetivos

    frames = []
    for idx in range(len(historial)):
        frame = _renderizar_frame(historial, idx, obj_frente)
        frames.append(frame)

    # Pausa de 3 fotogramas al final
    for _ in range(3):
        frames.append(frames[-1])

    try:
        imageio.mimsave(str(p_salida), frames, fps=fps)
    except Exception as exc:
        # No se deja un archivo corrupto ni se cambia de formato sin avisar.
        if p_salida.exists():
            p_salida.unlink()
        raise RuntimeError(f"No se pudo generar el video en {p_salida}: {exc}") from exc

    if not p_salida.exists() or p_salida.stat().st_size == 0:
        if p_salida.exists():
            p_salida.unlink()
        raise RuntimeError(f"No se pudo generar el video en {p_salida}: el archivo quedó vacío")

    if p_salida.suffix.lower() == ".mp4":
        with open(p_salida, "rb") as f:
            cabecera = f.read(8)
        if cabecera[4:8] != b"ftyp":
            p_salida.unlink()
            raise RuntimeError(f"No se pudo generar el video en {p_salida}: el archivo no es un MP4 válido")

    return p_salida
