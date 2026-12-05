# SpiruLux

Sistema inteligente para la optimización multiobjetivo de la operación de un fotobiorreactor de espirulina (*Arthrospira platensis*) mediante algoritmos genéticos.

## Contexto

La espirulina se cultiva en fotobiorreactores cerrados con iluminación LED. En este tipo de sistema intervienen doce variables de operación: ocho intensidades de luz en franjas de tres horas, el espesor del cultivo, la dilución diaria, la inyección de CO₂ y la potencia de mezclado. Estas variables se afectan entre sí y producen cuatro resultados que se contradicen: productividad de biomasa, energía por gramo, eficiencia de CO₂ y estrés lumínico. Subir la luz aumenta la producción pero también el consumo y el estrés; bajar el CO₂ ahorra gas pero limita el crecimiento y puede alterar el pH.

Elegir manualmente una combinación adecuada no es viable. SpiruLux resuelve el problema con dos piezas: un simulador físico-biológico que convierte los doce números en cuatro objetivos en tiempo simulado, y un algoritmo genético NSGA-II que explora planes y entrega un frente de Pareto con las mejores opciones de equilibrio. La fórmula de aptitud en producto se calcula siempre. Las salidas son tablas, gráficas de evolución y del frente, perfiles de luz, series temporales y un video resumen, todo disponible en una interfaz web.

## Instalación

Se requiere Python 3.13. Desde la raíz del repositorio:

**Git Bash:**

```bash
cd /d/USER/Documents/IA/spirulux
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
```

**PowerShell:**

```powershell
cd D:\USER\Documents\IA\spirulux
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Quedan instalados NumPy, pandas, Matplotlib, imageio, imageio-ffmpeg, pytest y Streamlit.

## Cómo ejecutar

```bash
python -m pytest -q
python main.py --modo demo --semilla 42
python -m streamlit run app.py
```

- El primer comando corre las 246 pruebas automáticas.
- El segundo ejecuta la optimización completa por terminal: imprime el resumen, genera tablas, gráficas y video en `resultados/`, y termina en aproximadamente 10 segundos con código de salida 0.
- El tercero abre la interfaz en `http://localhost:8501`. Dentro de la página, configura el modo, la semilla y los ajustes del algoritmo en el panel izquierdo, y presiona **Iniciar Optimización SpiruLux**. Después aparecen los indicadores clave y cinco pestañas: frente de Pareto, perfil de luz, dinámica del reactor, comparativa con escenarios de referencia y video resumen.

## Uso mínimo del simulador

```python
from src.modelo.parametros import cargar_escenario
from src.modelo.simulador import simular

esc = cargar_escenario()
r = simular(poblacion, esc)
r.a_matriz()
r.violacion
```

`poblacion` tiene forma `(N, 12)` en el orden de `NOMBRES_GENES`. `a_matriz()` devuelve `(N, 4)` con productividad, energía por gramo, eficiencia de CO₂ y estrés lumínico. `violacion` vale 0 cuando el plan cumple las restricciones.

## Restricciones (notación de conjuntos)

El plan factible `F` es el conjunto de individuos `x ∈ ℝ¹²` tales que:

- `I = { i ∈ ℕ : 1 ≤ i ≤ 8 }` (bloques de luz de 3 h).
- `q_i(x) ∈ [0, 400]` µmol m⁻² s⁻¹, ∀ `i ∈ I`.
- `L(x) ∈ [2, 10]` cm, `D(x) ∈ [0.05, 0.6]` d⁻¹.
- `C(x) ∈ [0, 2]` mL min⁻¹ L⁻¹, `P(x) ∈ [5, 100]` W m⁻³.
- `X(t; x) ∈ [0.1, 2.5]` g L⁻¹, ∀ `t` simulado.
- `pH(t; x) ∈ [8.5, 11]`, ∀ `t` simulado.
- `x_j ≥ 0` ∀ `j ∈ {1, …, 12}`, con `L(x) > 0`.

`F = { x ∈ ℝ¹² : x cumple todas las condiciones anteriores }`. Un individuo fuera de `F` tiene `violacion > 0`.

## Estructura

| Carpeta | Contenido |
|---|---|
| `config/` | Parámetros con fuente, unidad y estado; datos de referencia; catálogo de reactores |
| `src/modelo/` | Simulación física-biológica, transferencia de gases y análisis de sensibilidad |
| `src/ag/` | Algoritmo genético NSGA-II, aptitud, restricciones y operadores |
| `src/salidas/` | Tablas, gráficas y video |
| `tests/` | Pruebas automáticas |
| `docs/` | Fuentes verificadas |
| `resultados/` | Salidas generadas; no se suben a Git |

## Honestidad de los resultados

Los valores son de simulación con parámetros de literatura, no mediciones propias. La validación del crecimiento cubre un solo caso (Farges 2009, ~14 % por debajo, tolerancia 20 % documentada). La energía incluye LED y mezclado, pero depende de un acople óptico supuesto en 1.0; no se presentan ahorros como cifras validadas. El caso de Kishi no se reproduce y se reporta como diferencia. El análisis de sensibilidad muestra que el acople óptico y la temperatura son los supuestos más influyentes. Las limitaciones vigentes viajan en `r.advertencias` y las fuentes están registradas en `docs/fuentes.md`. La energía se reporta solo en kWh.
