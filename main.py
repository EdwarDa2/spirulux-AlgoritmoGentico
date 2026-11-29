"""Punto de entrada principal para SpiruLux.

Responsable: Persona B (Regla C13)
Requisitos del proyecto:
- Ejecución completa y modo demo en menos de 30 segundos (Regla R5).
- Comparación contra luz continua y soluciones aleatorias (Propuesta del profesor).
- Salidas estructuradas: tablas (CSV/MD), gráficas 2D y video resumen en resultados/.
- Sin finanzas: energía reportada solo en kWh (Regla C10).
- Declaración de advertencias y limitaciones físicas vigentes (Regla C9).
"""
import argparse
import sys
import time
from pathlib import Path
from typing import Optional, List

from src.modelo.parametros import cargar_escenario
from src.modelo.simulador import ADVERTENCIAS
from src.ag.individuo import cargar_config_ag
from src.ag.ag import ejecutar_ag
from src.salidas.tablas import (
    guardar_tablas,
    tabla_comparativa_baselines,
    dataframe_a_markdown,
)
from src.salidas.graficas import guardar_todas_las_graficas
from src.salidas.video import generar_video_resumen

RUTA_BASE = Path(__file__).resolve().parent
RUTA_RESULTADOS = RUTA_BASE / "resultados"


def construir_parser() -> argparse.ArgumentParser:
    """Configura los argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="SpiruLux — Optimización Multiobjetivo de Fotobiorreactores con Algoritmos Genéticos"
    )
    parser.add_argument(
        "--modo",
        choices=["demo", "completo"],
        default="demo",
        help="Modo de ejecución: 'demo' (< 30 s, R5) o 'completo' (exploración exhaustiva)",
    )
    parser.add_argument(
        "--semilla",
        type=int,
        default=None,
        help="Semilla aleatoria fija para reproducibilidad determinista (C4)",
    )
    parser.add_argument(
        "--dir-salida",
        type=str,
        default=str(RUTA_RESULTADOS),
        help="Directorio de destino para tablas, gráficas y video",
    )
    parser.add_argument(
        "--sin-video",
        action="store_true",
        help="Omitir generación del video resumen de optimización",
    )
    return parser


def main(args: Optional[List[str]] = None) -> int:
    """Función principal de orquestación de SpiruLux."""
    parser = construir_parser()
    opciones = parser.parse_args(args)

    t_inicio_total = time.perf_counter()

    print("=" * 76)
    print("   SpiruLux — Optimización de Fotobiorreactor de Espirulina (NSGA-II)")
    print("=" * 76)
    print(f"Modo seleccionado : {opciones.modo.upper()}")
    print(f"Directorio salida : {opciones.dir_salida}")

    # 1. Cargar configuraciones
    escenario = cargar_escenario("escenario_base")
    config_ag = cargar_config_ag()

    semilla = opciones.semilla if opciones.semilla is not None else int(config_ag.get("semilla", 42))
    print(f"Semilla fija      : {semilla} (C4 Determinismo)")

    # 2. Ejecutar Algoritmo Genético
    print("\n[1/4] Ejecutando optimización multiobjetivo con NSGA-II...")
    t_ag_inicio = time.perf_counter()

    resultado_ag = ejecutar_ag(
        escenario=escenario,
        config_ag=config_ag,
        modo=opciones.modo,
        semilla=semilla,
    )
    t_ag_fin = time.perf_counter()
    print(f"      -> Optimización completada en {t_ag_fin - t_ag_inicio:.2f} s")
    print(f"      -> Tamaño del frente de Pareto final: {len(resultado_ag.frente_pareto_genes)} soluciones")

    # 3. Exportar Tablas y análisis comparativo
    dir_salida = Path(opciones.dir_salida)
    print("\n[2/4] Generando tablas y comparativas con baselines...")
    rutas_tablas = guardar_tablas(resultado_ag, escenario, directorio=dir_salida, config_ag=config_ag)
    for k, ruta in rutas_tablas.items():
        if k.endswith("_md"):
            print(f"      -> Guardado: {ruta.name}")

    # 4. Generar Gráficas 2D
    print("\n[3/4] Renderizando gráficas 2D (Pareto, evolución, luz, series)...")
    dir_graficas = dir_salida / "graficas"
    rutas_graficas = guardar_todas_las_graficas(resultado_ag, escenario, directorio=dir_graficas)
    for k, ruta in rutas_graficas.items():
        print(f"      -> Guardado: {ruta.name}")

    # 5. Generar Video Resumen
    if not opciones.sin_video:
        print("\n[4/4] Compilando video resumen de optimización generacional...")
        ruta_video = dir_salida / "video_resumen_optimizacion.mp4"
        ruta_vid_gen = generar_video_resumen(resultado_ag, ruta_salida=ruta_video, fps=4)
        print(f"      -> Guardado: {ruta_vid_gen.name}")
    else:
        print("\n[4/4] Video omitido por bandera --sin-video.")

    t_fin_total = time.perf_counter()
    duracion_total = t_fin_total - t_inicio_total

    # Mostrar resumen en consola
    print("\n" + "=" * 76)
    print("                     RESUMEN DE RESULTADOS")
    print("=" * 76)

    df_comp = tabla_comparativa_baselines(resultado_ag, escenario, config_ag=config_ag)
    print("\n" + dataframe_a_markdown(df_comp) + "\n")

    print("-" * 76)
    print("TOP 3 INDIVIDUOS REPRESENTATIVOS SELECCIONADOS:")
    for ind in resultado_ag.mejores_tres:
        print(f"\n* {ind['criterio']}:")
        print(f"  - Aptitud producto : {ind['aptitud_producto']:.4f} | Factible: {ind['factible']}")
        print(f"  - Productividad    : {ind['objetivos']['productividad_biomasa']:.4f} g/L/d")
        print(f"  - Energía consumida: {ind['objetivos']['energia_por_gramo']:.4f} kWh/g")
        print(f"  - Eficiencia CO2   : {ind['objetivos']['eficiencia_co2'] * 100:.1f} %")
        print(f"  - Estrés lumínico  : {ind['objetivos']['estres_luminico']:.2f} µmol/m²")

    print("\n" + "-" * 76)
    print("LIMITACIONES FÍSICAS VIGENTES DEL MODELO (Reglas C9/C10):")
    for adv in ADVERTENCIAS:
        print(f"  [!] {adv}")
    print("  [!] Sin análisis financiero: la energía se reporta en kWh.")

    print("\n" + "=" * 76)
    print(f"Tiempo total transcurrido: {duracion_total:.2f} segundos")
    if opciones.modo == "demo":
        if duracion_total < 30.0:
            print(">>> CUMPLE REGLA R5: Demostración completada en MENOS de 30 segundos <<<")
        else:
            print(">>> ATENCIÓN: La demostración superó los 30 segundos <<<")
    print("=" * 76)

    return 0


if __name__ == "__main__":
    sys.exit(main())
