import pytest
import streamlit as st
from unittest.mock import MagicMock, patch

from src.modelo.parametros import cargar_escenario
from src.modelo.simulador import ADVERTENCIAS
from src.ag.individuo import cargar_config_ag
from src.ag.ag import ResultadoAG, ejecutar_ag
from src.ag.aptitud import EscalaNormalizacion
import numpy as np

from app import (
    FORMULA_APTITUD,
    inicializar_estado_sesion,
    render_encabezado_y_advertencias,
    render_sidebar,
    ejecutar_optimizacion_ui,
    render_kpis_mejor_individuo,
    render_pestanas_resultados,
    main,
)


@pytest.fixture
def escenario():
    return cargar_escenario()


@pytest.fixture
def config_ag():
    return cargar_config_ag()


@pytest.fixture
def resultado_ag_demo(escenario, config_ag):
    escala = EscalaNormalizacion(
        minimos=np.array([0.05, 0.05, 0.10, 0.0]),
        maximos=np.array([0.40, 1.50, 0.95, 200.0]),
    )
    return ejecutar_ag(
        escenario=escenario,
        config_ag=config_ag,
        modo="demo",
        semilla=42,
        escala=escala,
    )


def test_app_importa_correctamente():
    import app
    assert hasattr(app, "inicializar_estado_sesion")
    assert hasattr(app, "render_encabezado_y_advertencias")
    assert hasattr(app, "render_sidebar")
    assert hasattr(app, "ejecutar_optimizacion_ui")
    assert hasattr(app, "render_kpis_mejor_individuo")
    assert hasattr(app, "render_pestanas_resultados")
    assert hasattr(app, "main")


def test_inicializar_estado_sesion():
    inicializar_estado_sesion()
    claves_esperadas = [
        "resultado_ag",
        "duracion_total",
        "modo_ejecutado",
        "tablas_rutas",
        "graficas_rutas",
        "video_ruta",
    ]
    for k in claves_esperadas:
        assert k in st.session_state
        assert st.session_state[k] is None


def test_render_encabezado_y_advertencias():
    with patch("streamlit.title") as mock_title, \
         patch("streamlit.markdown") as mock_markdown, \
         patch("streamlit.expander") as mock_expander:
        render_encabezado_y_advertencias()

    assert mock_title.called
    # El panel de limitaciones debe estar abierto para que su texto se vea.
    assert mock_expander.call_args.kwargs.get("expanded") is True

    textos = "\n".join(str(llamada.args[0]) for llamada in mock_markdown.call_args_list)
    assert FORMULA_APTITUD in textos
    assert "Consideraciones del modelo físico-biológico:" in textos
    for advertencia in ADVERTENCIAS:
        assert advertencia in textos
    assert "Sin finanzas" in textos
    assert "kWh" in textos
    assert "kWh/g" in textos
    assert "profesor" not in textos.lower()


def test_render_sidebar_retorna_parametros_validos(config_ag):
    # La semilla se lee en la barra lateral; población y generaciones usan
    # st.number_input dentro del panel avanzado. Valores distintos comprueban
    # que cada widget alimenta su clave en params_ui.
    with patch("streamlit.sidebar.selectbox", return_value="demo"), \
         patch("streamlit.sidebar.number_input", return_value=77) as mock_semilla, \
         patch("streamlit.sidebar.expander"), \
         patch("streamlit.number_input", side_effect=[45, 22]) as mock_num, \
         patch("streamlit.sidebar.checkbox", return_value=True), \
         patch("streamlit.sidebar.button", return_value=False):

        params = render_sidebar(config_ag)

    assert isinstance(params, dict)
    assert params["modo"] == "demo"
    assert params["semilla"] == 77
    assert params["tamano_poblacion"] == 45
    assert params["generaciones"] == 22
    assert params["generar_video"] is True
    assert params["ejecutar"] is False
    assert mock_semilla.call_count == 1
    assert mock_num.call_count == 2


def test_ejecutar_optimizacion_ui_mide_el_proceso_completo(escenario, config_ag, tmp_path):
    inicializar_estado_sesion()

    params_ui = {
        "modo": "demo",
        "semilla": 42,
        "tamano_poblacion": 10,
        "generaciones": 2,
        "generar_video": True,
        "ejecutar": True,
    }
    resultado = MagicMock(spec=ResultadoAG)

    with patch("app.RUTA_RESULTADOS", tmp_path), \
         patch("app.time.perf_counter", side_effect=[10.0, 70.0]), \
         patch("app.ejecutar_ag", return_value=resultado) as mock_ag, \
         patch("app.guardar_tablas", return_value={}) as mock_tablas, \
         patch("app.guardar_todas_las_graficas", return_value={}) as mock_graficas, \
         patch("app.generar_video_resumen", return_value=tmp_path / "video.mp4") as mock_video:

        res = ejecutar_optimizacion_ui(escenario=escenario, config_ag=config_ag, params_ui=params_ui)

    assert res is resultado
    assert mock_ag.called
    assert mock_tablas.called
    assert mock_graficas.called
    assert mock_video.called
    # 60 s incluyen optimización + tablas + gráficas + video.
    assert st.session_state.duracion_total == pytest.approx(60.0)
    assert st.session_state.video_ruta == tmp_path / "video.mp4"


def test_ejecutar_optimizacion_ui_ejecuta_y_actualiza_sesion(escenario, config_ag, tmp_path):
    inicializar_estado_sesion()

    params_ui = {
        "modo": "demo",
        "semilla": 42,
        "tamano_poblacion": 10,
        "generaciones": 2,
        "generar_video": False,
        "ejecutar": True,
    }

    mock_progress = MagicMock()
    mock_status = MagicMock()

    with patch("app.RUTA_RESULTADOS", tmp_path):
        res = ejecutar_optimizacion_ui(
            escenario=escenario,
            config_ag=config_ag,
            params_ui=params_ui,
            progress_bar=mock_progress,
            status_text=mock_status,
        )

        assert isinstance(res, ResultadoAG)
        assert st.session_state.resultado_ag is res
        assert st.session_state.duracion_total is not None
        assert st.session_state.duracion_total > 0
        assert st.session_state.modo_ejecutado == "demo"
        assert st.session_state.tablas_rutas is not None
        assert st.session_state.graficas_rutas is not None


def test_render_kpis_muestra_formula_y_valor(resultado_ag_demo):
    mock_col = MagicMock()
    with patch("streamlit.columns", side_effect=lambda n: [mock_col] * n), \
         patch("streamlit.subheader"), \
         patch("streamlit.markdown") as mock_markdown:
        render_kpis_mejor_individuo(resultado_ag_demo, duracion=5.2)

    textos = "\n".join(str(llamada.args[0]) for llamada in mock_markdown.call_args_list)
    assert FORMULA_APTITUD in textos
    valor = f"{resultado_ag_demo.mejores_tres[0]['aptitud_producto']:.4f}"
    assert valor in textos

    etiquetas = " ".join(str(c.kwargs.get("label", "")) for c in mock_col.metric.call_args_list)
    assert "Aptitud en producto" in etiquetas
    assert "profesor" not in etiquetas.lower()


def test_render_pestanas_resultados(resultado_ag_demo, escenario, config_ag):
    mock_tab = MagicMock()
    with patch("streamlit.tabs", return_value=[mock_tab] * 5), \
         patch("streamlit.pyplot") as mock_pyplot, \
         patch("streamlit.dataframe") as mock_df, \
         patch("streamlit.selectbox", return_value=resultado_ag_demo.mejores_tres[0]["criterio"]), \
         patch("streamlit.download_button") as mock_dl:

        render_pestanas_resultados(resultado_ag_demo, escenario, config_ag)
        assert mock_pyplot.called
        assert mock_df.called
        assert mock_dl.called


def test_main_flujo_con_estado_previo(resultado_ag_demo):
    inicializar_estado_sesion()
    st.session_state.resultado_ag = resultado_ag_demo
    st.session_state.duracion_total = 6.5

    with patch("app.render_sidebar", return_value={"ejecutar": False}), \
         patch("app.render_kpis_mejor_individuo") as mock_kpis, \
         patch("app.render_pestanas_resultados") as mock_tabs:

        main()
        assert mock_kpis.called
        assert mock_tabs.called


def test_main_no_afirma_cumplimiento_si_excede_el_objetivo():
    inicializar_estado_sesion()

    def simular_ejecucion(**kwargs):
        st.session_state.duracion_total = 51.0
        st.session_state.resultado_ag = MagicMock(spec=ResultadoAG)
        return st.session_state.resultado_ag

    with patch("app.render_sidebar", return_value={"modo": "demo", "ejecutar": True}), \
         patch("app.st.subheader"), \
         patch("app.st.progress"), \
         patch("app.st.empty"), \
         patch("app.st.spinner"), \
         patch("app.st.success") as mock_success, \
         patch("app.st.warning") as mock_warning, \
         patch("app.ejecutar_optimizacion_ui", side_effect=simular_ejecucion), \
         patch("app.render_kpis_mejor_individuo"), \
         patch("app.render_pestanas_resultados"):

        main()

    assert mock_warning.called
    mensaje = " ".join(str(llamada.args[0]) for llamada in mock_warning.call_args_list)
    assert "51.00" in mensaje
    assert "superior al objetivo" in mensaje
    assert not mock_success.called


def test_main_informa_el_tiempo_real_cuando_termina_a_tiempo():
    inicializar_estado_sesion()

    def simular_ejecucion(**kwargs):
        st.session_state.duracion_total = 12.5
        st.session_state.resultado_ag = MagicMock(spec=ResultadoAG)
        return st.session_state.resultado_ag

    with patch("app.render_sidebar", return_value={"modo": "demo", "ejecutar": True}), \
         patch("app.st.subheader"), \
         patch("app.st.progress"), \
         patch("app.st.empty"), \
         patch("app.st.spinner"), \
         patch("app.st.success") as mock_success, \
         patch("app.st.warning") as mock_warning, \
         patch("app.ejecutar_optimizacion_ui", side_effect=simular_ejecucion), \
         patch("app.render_kpis_mejor_individuo"), \
         patch("app.render_pestanas_resultados"):

        main()

    assert mock_success.called
    mensaje = " ".join(str(llamada.args[0]) for llamada in mock_success.call_args_list)
    assert "12.50" in mensaje
    assert "Proceso completo" in mensaje
    assert not mock_warning.called
