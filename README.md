# SpiruLux

Sistema inteligente para la optimización multiobjetivo de la operación de un fotobiorreactor de espirulina (*Arthrospira platensis*) mediante algoritmos genéticos.

Un individuo es un plan de operación de 12 genes reales. El simulador evalúa el plan en **tiempo simulado** (días y horas, sin espera real) y devuelve cuatro objetivos que se contradicen entre sí. El motor principal del algoritmo es NSGA-II; la fórmula de aptitud en producto pedida por el profesor se calcula siempre.

## Instalación y uso

```bash
python -m venv .venv
.venv\Scripts\activate          # Git Bash: source .venv/Scripts/activate
pip install -r requirements.txt
.venv\Scripts\python -m pytest -q
python -m streamlit run app.py     # interfaz web (con el entorno activado)
```

Uso mínimo del simulador:

```python
from src.modelo.parametros import cargar_escenario
from src.modelo.simulador import simular

esc = cargar_escenario()
r = simular(poblacion, esc)     # poblacion: (N, 12) en el orden NOMBRES_GENES
r.a_matriz()                    # (N, 4): productividad, energía por gramo, eficiencia de CO₂, estrés
r.violacion                     # 0 = plan factible
```

La interfaz completa y lo que debe construir la Persona B están en `docs/INTEGRACION_PERSONA_B.md`.

## Restricciones (notación de conjuntos)

El plan factible `F` es el conjunto de individuos `x ∈ ℝ¹²` tales que:

- `I = { i ∈ ℕ : 1 ≤ i ≤ 8 }` (bloques de luz de 3 h).
- `q_i(x) ∈ [0, 400]` µmol m⁻² s⁻¹, ∀ `i ∈ I` (rango cerrado en `config/ag.json`).
- `L(x) ∈ [2, 10]` cm (espesor), `D(x) ∈ [0.05, 0.6]` d⁻¹ (dilución).
- `C(x) ∈ [0, 2]` mL min⁻¹ L⁻¹ (CO₂), `P(x) ∈ [5, 100]` W m⁻³ (mezclado).
- `X(t; x) ∈ [0.1, 2.5]` g L⁻¹, ∀ `t` simulado.
- `pH(t; x) ∈ [8.5, 11]`, ∀ `t` simulado.
- `x_j ≥ 0` ∀ `j ∈ {1, …, 12}`, con `L(x) > 0`.

`F = { x ∈ ℝ¹² : x cumple todas las condiciones anteriores }`. Un individuo fuera de `F` tiene `violacion > 0`.

## Estructura

| Carpeta | Contenido |
|---|---|
| `config/` | Parámetros con fuente, unidad y estado; datos de referencia; catálogo de reactores |
| `src/modelo/` | Física y simulador (Persona A) |
| `src/ag/` | Algoritmo genético (Persona B) |
| `src/salidas/` | Tablas, gráficas y video (Persona B) |
| `tests/` | Pruebas automáticas |
| `docs/` | Contexto, reglas, fuentes, flujo e integración |
| `resultados/` | Salidas generadas; no se suben a Git |

## Honestidad de los resultados

Los valores son de **simulación con parámetros de literatura**, no mediciones propias. La validación del crecimiento cubre un solo caso (Farges 2009, ~14 % por debajo, tolerancia 20 % documentada). La energía depende de un acople óptico supuesto en 1.0 y no se presentan ahorros como cifras validadas. Las limitaciones vigentes viajan en `r.advertencias` y se detallan en `CONTEXTO_PROYECTO.md` (sección 11). Sin finanzas: energía solo en kWh.

El análisis de sensibilidad de los parámetros provisionales está en `docs/SENSIBILIDAD.md`: el acople óptico y la temperatura son los supuestos más influyentes; `kLa_max` mueve sobre todo el pH.

Reglas del equipo: `REGLAS_DEL_PROYECTO.md`. Contexto total: `CONTEXTO_PROYECTO.md`.
