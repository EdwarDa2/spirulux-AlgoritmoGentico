"""SpiruLux — Dashboard Interactivo Web para Optimización de Fotobiorreactores.

Interfaz gráfica desarrollada en Streamlit.

- Modo rápido (demo) con visualizaciones estrictamente 2D (sin 3D).
- Sin finanzas ni costos: la energía se reporta en kWh y kWh/g.
- Panel visible con las limitaciones del modelo físico.
- La fórmula de aptitud en producto se muestra siempre junto a su valor.
"""
import copy
import time
from pathlib import Path
from typing import Dict, Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

from src.modelo.parametros import cargar_escenario
from src.modelo.simulador import ADVERTENCIAS
from src.ag.individuo import cargar_config_ag
from src.ag.ag import ejecutar_ag, ResultadoAG, HistorialGeneracion
from src.salidas.tablas import (
    guardar_tablas,
    tabla_comparativa_baselines,
    tabla_mejores_tres,
    tabla_historial_generaciones,
)
from src.salidas.graficas import (
    graficar_frente_pareto_2d,
    graficar_evolucion_aptitud,
    graficar_perfil_luz,
    graficar_series_temporales,
    guardar_todas_las_graficas,
)
from src.salidas.video import generar_video_resumen

RUTA_BASE = Path(__file__).resolve().parent
RUTA_RESULTADOS = RUTA_BASE / "resultados"

FORMULA_APTITUD = "Aptitud = z0 · (1/z1) · z2 · (1/z3) / (1 + violación)"
LIMITE_SEGUNDOS = 30.0


def aplicar_estilos_tipografia() -> None:
    """Ajusta el tamaño y peso de las fuentes para una apariencia sobria y proporcionada."""
    st.markdown(
        """
        <style>
        /* Ajuste de encabezados */
        h1, .stTitle { font-size: 1.55rem !important; font-weight: 600 !important; margin-bottom: 0.3rem !important; }
        h2, .stHeader { font-size: 1.30rem !important; font-weight: 600 !important; margin-top: 0.8rem !important; margin-bottom: 0.3rem !important; }
        h3, .stSubheader { font-size: 1.10rem !important; font-weight: 600 !important; margin-top: 0.6rem !important; margin-bottom: 0.3rem !important; }
        
        /* Ajuste de tarjetas de métricas (KPIs) */
        div[data-testid="stMetricValue"] { font-size: 1.20rem !important; font-weight: 600 !important; }
        div[data-testid="stMetricLabel"] { font-size: 0.82rem !important; font-weight: 500 !important; color: #444 !important; }
        div[data-testid="stMetricDelta"] { font-size: 0.78rem !important; }

        /* Ajuste de pestañas */
        .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
            font-size: 0.90rem !important; font-weight: 500 !important;
        }

        /* Márgenes de contenedor */
        .block-container { padding-top: 1.8rem !important; padding-bottom: 2rem !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def inicializar_estado_sesion() -> None:
    """Inicializa variables en st.session_state para mantener persistencia entre recargas."""
    if "resultado_ag" not in st.session_state:
        st.session_state.resultado_ag = None
    if "duracion_total" not in st.session_state:
        st.session_state.duracion_total = None
    if "modo_ejecutado" not in st.session_state:
        st.session_state.modo_ejecutado = None
    if "tablas_rutas" not in st.session_state:
        st.session_state.tablas_rutas = None
    if "graficas_rutas" not in st.session_state:
        st.session_state.graficas_rutas = None
    if "video_ruta" not in st.session_state:
        st.session_state.video_ruta = None


def render_encabezado_y_advertencias() -> None:
    """Renderiza el título, la descripción, la fórmula de aptitud y las limitaciones del modelo."""
    st.title("SpiruLux — Optimización de Fotobiorreactor de Espirulina")
    st.markdown(
        """
        Sistema inteligente para la optimización multiobjetivo de la operación de un fotobiorreactor
        de *Arthrospira platensis* mediante algoritmos genéticos (NSGA-II).
        """
    )
    st.markdown(f"**{FORMULA_APTITUD}** — zk es el objetivo normalizado en [1, 10]; las minimizaciones usan inversos.")

    # Limitaciones del modelo y energía en kWh, visibles desde el inicio.
    with st.expander("Limitaciones del modelo y energía en kWh", expanded=True):
        st.markdown("**Consideraciones del modelo físico-biológico:**")
        for adv in ADVERTENCIAS:
            st.markdown(f"- *{adv}*")
        st.markdown("- **Sin finanzas ni costos monetarios:** La energía se calcula y reporta exclusivamente en **kWh** y **kWh/g**.")
        st.markdown("- **Tiempo simulado:** Las horas y días corresponden a simulación biológica determinista.")


def render_sidebar(config_ag: Dict[str, Any]) -> Dict[str, Any]:
    """Construye los controles de la barra lateral y retorna la configuración seleccionada."""
    st.sidebar.header("Panel de Control")

    # 1. Selector de modo de ejecución
    modo = st.sidebar.selectbox(
        "Modo de ejecución:",
        options=["demo", "completo"],
        index=0,
        help="El modo 'demo' es el modo rápido: todo el proceso tiene como objetivo completarse en menos de 30 s.",
    )

    cfg_modo = config_ag.get("modo_demo" if modo == "demo" else "modo_completo", {})

    # 2. Semilla fija para obtener resultados reproducibles
    semilla_default = int(config_ag.get("semilla", 42))
    semilla = st.sidebar.number_input(
        "Semilla aleatoria (resultados reproducibles):",
        value=semilla_default,
        step=1,
        help="Garantiza que la ejecución sea completamente reproducible.",
    )

    # 3. Opciones avanzadas del AG
    with st.sidebar.expander("Ajustes del Algoritmo Genético", expanded=False):
        tam_pob_default = int(cfg_modo.get("tamano_poblacion", 30 if modo == "demo" else 100))
        n_gen_default = int(cfg_modo.get("generaciones", 15 if modo == "demo" else 50))

        tamano_poblacion = st.number_input(
            "Tamaño de población:",
            min_value=10,
            max_value=300,
            value=tam_pob_default,
            step=5,
        )
        generaciones = st.number_input(
            "Número de generaciones:",
            min_value=2,
            max_value=150,
            value=n_gen_default,
            step=5,
        )

    # 4. Opción para generar video
    generar_video = st.sidebar.checkbox(
        "Compilar video resumen (.mp4)",
        value=True,
        help="Genera un video animado mostrando la evolución de aptitud y el frente de Pareto.",
    )

    st.sidebar.markdown("---")

    # 5. Botón de ejecución
    ejecutar = st.sidebar.button(
        "Iniciar Optimización SpiruLux",
        type="primary",
        use_container_width=True,
    )

    return {
        "modo": modo,
        "semilla": int(semilla),
        "tamano_poblacion": int(tamano_poblacion),
        "generaciones": int(generaciones),
        "generar_video": bool(generar_video),
        "ejecutar": bool(ejecutar),
    }


def ejecutar_optimizacion_ui(
    escenario: Dict[str, Any],
    config_ag: Dict[str, Any],
    params_ui: Dict[str, Any],
    progress_bar: Optional[Any] = None,
    status_text: Optional[Any] = None,
) -> ResultadoAG:
    """Ejecuta el ciclo de optimización con actualización reactiva en Streamlit."""
    t_inicio = time.perf_counter()

    cfg_ag = copy.deepcopy(config_ag)
    modo = params_ui["modo"]
    seccion_modo = "modo_demo" if modo == "demo" else "modo_completo"
    cfg_ag[seccion_modo]["tamano_poblacion"] = params_ui["tamano_poblacion"]
    cfg_ag[seccion_modo]["generaciones"] = params_ui["generaciones"]

    total_gen = params_ui["generaciones"]

    def callback_ui(item: HistorialGeneracion):
        if progress_bar is not None:
            pct = min(1.0, (item.generacion + 1) / total_gen)
            progress_bar.progress(pct)
        if status_text is not None:
            status_text.markdown(
                f"**Generación {item.generacion + 1} / {total_gen}** — "
                f"Mejor aptitud: `{item.mejor_aptitud:.4f}` | "
                f"Factibles: `{item.n_factibles}` | "
                f"Pareto: `{item.tamano_frente_pareto}`"
            )

    resultado_ag = ejecutar_ag(
        escenario=escenario,
        config_ag=cfg_ag,
        modo=modo,
        semilla=params_ui["semilla"],
        callback=callback_ui,
    )

    dir_salida = RUTA_RESULTADOS
    dir_salida.mkdir(parents=True, exist_ok=True)

    rutas_tablas = guardar_tablas(resultado_ag, escenario, directorio=dir_salida, config_ag=cfg_ag)
    rutas_graficas = guardar_todas_las_graficas(resultado_ag, escenario, directorio=dir_salida / "graficas")

    ruta_video = None
    if params_ui.get("generar_video", True):
        p_vid = dir_salida / "video_resumen_optimizacion.mp4"
        ruta_video = generar_video_resumen(resultado_ag, ruta_salida=p_vid, fps=4)

    # El tiempo incluye la optimización y todas las salidas (tablas, gráficas y video).
    t_fin = time.perf_counter()
    duracion_total = t_fin - t_inicio

    st.session_state.resultado_ag = resultado_ag
    st.session_state.duracion_total = duracion_total
    st.session_state.modo_ejecutado = modo
    st.session_state.tablas_rutas = rutas_tablas
    st.session_state.graficas_rutas = rutas_graficas
    st.session_state.video_ruta = ruta_video

    return resultado_ag


def render_kpis_mejor_individuo(resultado_ag: ResultadoAG, duracion: Optional[float] = None) -> None:
    """Renderiza el panel de KPIs y tarjetas métricas del individuo con mejor equilibrio global."""
    st.subheader("Indicadores Clave del Plan Óptimo (Mejor Equilibrio Global)")
    st.markdown(f"**{FORMULA_APTITUD}** — valor del mejor plan: `{resultado_ag.mejores_tres[0]['aptitud_producto']:.4f}`")

    mejor = resultado_ag.mejores_tres[0]
    obj = mejor["objetivos"]
    prod = obj["productividad_biomasa"]
    energia = obj["energia_por_gramo"]
    co2 = obj["eficiencia_co2"] * 100.0
    estres = obj["estres_luminico"]
    aptitud = mejor["aptitud_producto"]
    factible = mejor["factible"]
    viol = mejor["violacion"]

    # Fila 1: Los 4 Objetivos de Optimización
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        label="Productividad Biomasa (Max)",
        value=f"{prod:.4f} g/L/d",
        help="Biomasa seca cosechada por litro y día en quimiostato.",
    )
    col2.metric(
        label="Consumo Energético (Min)",
        value=f"{energia:.4f} kWh/g",
        help="Electricidad total (LED + mezclado) por gramo cosechado, en kWh/g.",
    )
    col3.metric(
        label="Eficiencia CO₂ (Max)",
        value=f"{co2:.1f} %",
        help="Fracción del carbono inyectado que se convierte en biomasa.",
    )
    col4.metric(
        label="Estrés Lumínico (Min)",
        value=f"{estres:.1f} µmol/m²",
        help="Exposición acumulada sobre el umbral de fotoinhibición.",
    )

    # Fila 2: Aptitud en producto, factibilidad y rendimiento
    col5, col6, col7 = st.columns(3)
    col5.metric(
        label="Aptitud en producto",
        value=f"{aptitud:.4f}",
        help=f"{FORMULA_APTITUD}. zk normalizado en [1, 10], minimizaciones en inverso y épsilon > 0.",
    )
    col6.metric(
        label="Estado de Factibilidad",
        value="Factible (0 violaciones)" if factible else f"Infactible (viol: {viol:.4f})",
        delta="Cumple pH y Biomasa" if factible else "Viola restricciones",
        delta_color="normal" if factible else "inverse",
    )
    col7.metric(
        label="Frente de Pareto",
        value=f"{len(resultado_ag.frente_pareto_genes)} planes",
        delta=f"Tiempo: {duracion:.2f} s" if duracion is not None else None,
        help="Total de soluciones de compromiso no dominadas encontradas.",
    )


def render_pestanas_resultados(
    resultado_ag: ResultadoAG,
    escenario: Dict[str, Any],
    config_ag: Dict[str, Any],
) -> None:
    """Renderiza las 5 pestañas temáticas interactivas de análisis y resultados."""
    st.markdown("---")
    tab_pareto, tab_luz, tab_dinamica, tab_baselines, tab_video = st.tabs([
        "Frente de Pareto 2D",
        "Perfil de Luz Diario",
        "Dinámica del Reactor",
        "Comparativa Baselines y Tablas",
        "Video Resumen",
    ])

    # 1. Pestaña: Frente de Pareto 2D
    with tab_pareto:
        st.subheader("Proyecciones 2D del Frente de Pareto (sin vistas 3D)")
        st.markdown(
            "Espacio de soluciones no dominadas proyectado en pares de objetivos. "
            "Las estrellas destacan los **3 mejores individuos representativos**."
        )
        fig_pareto = graficar_frente_pareto_2d(resultado_ag)
        st.pyplot(fig_pareto)
        plt.close(fig_pareto)

        with st.expander("Ver Curva de Convergencia de Aptitud (Generación a Generación)", expanded=False):
            fig_ev = graficar_evolucion_aptitud(resultado_ag)
            st.pyplot(fig_ev)
            plt.close(fig_ev)

    # 2. Pestaña: Perfil de Luz Diario
    with tab_luz:
        st.subheader("Fotoperiodo Diario en 8 Bloques de 3 Horas")
        st.markdown(
            "Comparación de los perfiles de iluminación optimizados frente a la operación continua de referencia (Farges 2009: 135 µmol m⁻² s⁻¹)."
        )
        fig_luz = graficar_perfil_luz(resultado_ag)
        st.pyplot(fig_luz)
        plt.close(fig_luz)

        # Tabla de bloques
        filas_luz = []
        for ind in resultado_ag.mejores_tres:
            fila = {"Criterio": ind["criterio"]}
            for b in range(1, 9):
                fila[f"Bloque {b} ({(b-1)*3:02d}-{b*3:02d} h)"] = f"{ind['genes'][f'luz_bloque_{b}']:.1f} µmol"
            filas_luz.append(fila)
        st.dataframe(filas_luz, use_container_width=True)

    # 3. Pestaña: Dinámica del Reactor (Series Temporales)
    with tab_dinamica:
        st.subheader("Simulación Dinámica Continua en el Tiempo")
        st.markdown("Evolución de las variables de estado físico-químicas bajo el plan seleccionado:")

        opciones_criterio = [m["criterio"] for m in resultado_ag.mejores_tres]
        sel_criterio = st.selectbox("Seleccionar plan a simular dinámicamente:", opciones_criterio, index=0)

        # Buscar el individuo seleccionado
        ind_sel = next(m for m in resultado_ag.mejores_tres if m["criterio"] == sel_criterio)
        fig_dinamica = graficar_series_temporales(
            genes_individuo=ind_sel["genes_arreglo"],
            escenario=escenario,
            etiqueta=sel_criterio,
        )
        st.pyplot(fig_dinamica)
        plt.close(fig_dinamica)

    # 4. Pestaña: Comparativa Baselines y Tablas
    with tab_baselines:
        st.subheader("Comparativa de Desempeño: Algoritmo Genético vs. Baselines")
        st.markdown("Comparación cuantitativa contra luz continua y muestreo aleatorio:")

        df_comp = tabla_comparativa_baselines(resultado_ag, escenario, config_ag=config_ag)
        st.dataframe(df_comp, use_container_width=True)

        st.subheader("Detalle Completo de los 3 Mejores Individuos (Genes y Objetivos)")
        df_mejores = tabla_mejores_tres(resultado_ag)
        st.dataframe(df_mejores, use_container_width=True)

        with st.expander("Ver Historial Generacional Completo", expanded=False):
            df_hist = tabla_historial_generaciones(resultado_ag)
            st.dataframe(df_hist, use_container_width=True)

        # Botón de descarga
        csv_comp = df_comp.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Descargar Comparativa de Baselines (CSV)",
            data=csv_comp,
            file_name="comparativa_baselines_spirulux.csv",
            mime="text/csv",
        )

    # 5. Pestaña: Video Resumen
    with tab_video:
        st.subheader("Animación de la Optimización NSGA-II")
        st.markdown("Evolución del Frente de Pareto y convergencia de la aptitud a lo largo de las generaciones:")

        ruta_vid = st.session_state.video_ruta
        if ruta_vid is not None and Path(ruta_vid).exists():
            st.video(str(ruta_vid))
            with open(ruta_vid, "rb") as f_vid:
                st.download_button(
                    label="Descargar Video Resumen (.mp4)",
                    data=f_vid,
                    file_name="video_resumen_spirulux.mp4",
                    mime="video/mp4",
                )
        else:
            st.info("El video no fue generado en esta sesión (o la opción fue desmarcada en la barra lateral).")


def main():
    """Punto de entrada de la interfaz Streamlit."""
    aplicar_estilos_tipografia()
    inicializar_estado_sesion()
    escenario = cargar_escenario("escenario_base")
    config_ag = cargar_config_ag()

    render_encabezado_y_advertencias()
    params_ui = render_sidebar(config_ag)

    # Si se pulsa ejecutar, correr optimización con barra de progreso
    if params_ui["ejecutar"]:
        st.subheader("Ejecutando Optimización Multiobjetivo (NSGA-II)...")
        progreso = st.progress(0.0)
        estado = st.empty()

        with st.spinner("Simulando fotobiorreactor y optimizando frentes..."):
            res = ejecutar_optimizacion_ui(
                escenario=escenario,
                config_ag=config_ag,
                params_ui=params_ui,
                progress_bar=progreso,
                status_text=estado,
            )

        dur = st.session_state.duracion_total
        if params_ui["modo"] == "demo":
            if dur < LIMITE_SEGUNDOS:
                st.success(f"Proceso completo finalizado en {dur:.2f} s (modo rápido, objetivo < 30 s).")
            else:
                st.warning(f"Proceso completo finalizado en {dur:.2f} s: superior al objetivo de 30 s del modo rápido.")
        else:
            st.success(f"Proceso completo finalizado en {dur:.2f} s.")

    # Si ya hay un resultado disponible, renderizar el panel de KPIs y las pestañas
    if st.session_state.resultado_ag is not None:
        render_kpis_mejor_individuo(
            resultado_ag=st.session_state.resultado_ag,
            duracion=st.session_state.duracion_total,
        )
        render_pestanas_resultados(
            resultado_ag=st.session_state.resultado_ag,
            escenario=escenario,
            config_ag=config_ag,
        )
    elif not params_ui["ejecutar"]:
        st.info("Configura los parámetros en la barra lateral y presiona 'Iniciar Optimización SpiruLux' para comenzar.")


if __name__ == "__main__":
    main()
