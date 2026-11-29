import pytest
import streamlit as st
from unittest.mock import MagicMock, patch

from src.modelo.parametros import cargar_escenario
from src.ag.individuo import cargar_config_ag
from src.ag.ag import ResultadoAG, ejecutar_ag
from src.ag.aptitud import EscalaNormalizacion
import numpy as np

from app import (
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
        assert mock_markdown.called
        assert mock_expander.called


def test_render_sidebar_retorna_parametros_validos(config_ag):
    with patch("streamlit.sidebar.selectbox", return_value="demo"), \
         patch("streamlit.sidebar.number_input", side_effect=[42, 30, 15]), \
         patch("streamlit.sidebar.checkbox", return_value=True), \
         patch("streamlit.sidebar.button", return_value=False):
        
        params = render_sidebar(config_ag)
        assert isinstance(params, dict)
        assert params["modo"] == "demo"
        assert params["semilla"] == 42
        assert params["tamano_poblacion"] == 30
        assert params["generaciones"] == 15
        assert params["generar_video"] is True
        assert params["ejecutar"] is False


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


def test_render_kpis_mejor_individuo(resultado_ag_demo):
    mock_col = MagicMock()
    with patch("streamlit.columns", side_effect=lambda n: [mock_col] * n), \
         patch("streamlit.subheader") as mock_sub:
        render_kpis_mejor_individuo(resultado_ag_demo, duracion=5.2)
        assert mock_sub.called
        assert mock_col.metric.call_count >= 7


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
