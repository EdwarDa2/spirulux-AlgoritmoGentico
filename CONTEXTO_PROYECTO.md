# SpiruLux: contexto total del proyecto

- **Actualizado:** 2026-11-29
- **Roles:** Persona A (modelo y validación) · Persona B (algoritmo genético y salidas)
- **Documentos hermanos:** `REGLAS_DEL_PROYECTO.md`, `FLUJO_DE_TRABAJO.md`, `INTEGRACION_PERSONA_B.md`, `fuentes.md`

Este documento explica qué es el proyecto, cómo está armado, qué hace cada archivo y en qué estado está todo. Si algo aquí contradice a otro documento, se corrige este.

---

## 1. El proyecto en breve

**SpiruLux** es una aplicación en Python que usa un algoritmo genético para encontrar buenas formas de operar un fotobiorreactor de espirulina (*Arthrospira platensis*): cuánta luz dar y a qué horas, qué espesor de cultivo usar, cuánto cosechar, cuánto CO₂ inyectar y cuánta potencia gastar en mezclar.

Cada individuo del algoritmo es un **plan de operación**. Para evaluarlo, el sistema **simula** varios días de cultivo con un modelo físico-biológico y mide cuatro cosas: productividad, energía por gramo, eficiencia del CO₂ y estrés por luz. El algoritmo busca planes que equilibren esos cuatro objetivos, que se contradicen entre sí.

**Nombre largo:** Sistema inteligente para la optimización multiobjetivo de la operación de un fotobiorreactor de espirulina mediante algoritmos genéticos.
**Nombre corto:** SpiruLux.

**Los días y las horas son tiempo simulado.** Evaluar un plan toma milisegundos (100 individuos con 10 días simulados tardan 0.04 s, medido). Nada del programa espera tiempo real.

---

## 2. Contexto y problemática (resumen de la propuesta)

- La espirulina se consume por su alto contenido de proteína (50 a 70 %). En México tiene raíces históricas (el *tecuitlatl* del Lago de Texcoco).
- Cultivarla en fotobiorreactores cerrados con LED permite producir en poco espacio, pero gasta energía en tres frentes: luz, mezclado y suministro de CO₂.
- El crecimiento responde a la luz de forma no lineal (poca luz = lento, demasiada = inhibición). Al subir la densidad celular las células se autosombrean.
- La espirulina crece en medio alcalino y usa el carbono como bicarbonato. Mantener el pH inyectando CO₂ implica pérdidas hacia la atmósfera.
- Hoy la luz, el fotoperiodo, el espesor y la dilución se fijan por tanteo. Con 12 variables reales que interactúan, elegir a mano la mejor combinación es inviable.

**La propuesta que ya tiene el profesor no se modifica.** El código debe cumplir esa propuesta y lo que piden sus diapositivas.

---

## 3. Lo que exige la materia

**De la propuesta entregada:** algoritmo genético NSGA-II, frente de Pareto, 12 genes reales, 4 objetivos, simulación en tiempo simulado, salidas con al menos los mejores tres individuos, comparación contra luz continua y contra soluciones aleatorias.

**De las diapositivas del profesor (`2026_02_05_AG_Propuesta.pptx`):**
- La función de aptitud debe ser **un producto** de las variables de optimización, sin división entre cero, con análisis del rango de cada objetivo y con las minimizaciones como inversos.
- Salidas: gráfica de evolución de la aptitud, tabla del mejor individuo por generación, **video resumen** del proceso de optimización, tabla del mejor individuo con el resumen de variables y aptitud, y una salida gráfica de la solución.
- Restricciones expresadas con notación de conjuntos (intensivos o extensivos).
- Solo se aceptan propuestas cuyas salidas se puedan validar con observaciones o simulaciones, y con la base de conocimiento asegurada.
- **No finanzas.** Por eso la energía se reporta solo en kWh y no hay tarifas ni costos.

**Decisiones propias del equipo:** no habrá vista 3D del frente de Pareto; todo debe correr en menos de 30 segundos en modo demo.

---

## 4. Arquitectura general

```
   genes (N, 12)                    parámetros (config/*.json)
        |                                      |
        v                                      v
 +-----------------------------------------------------+
 |  SIMULADOR  (src/modelo/simulador.py)   [Persona A] |
 |   luz -> crecimiento -> energía -> (carbono, gases) |
 +-----------------------------------------------------+
        |   4 objetivos + violación + series de tiempo
        v
 +-----------------------------------------------------+
 |  ALGORITMO GENÉTICO (src/ag/)           [Persona B] |
 |   individuo, aptitud, operadores, restricciones, ag |
 +-----------------------------------------------------+
        |   historial por generación, mejores individuos
        v
 +-----------------------------------------------------+
 |  SALIDAS (src/salidas/)                 [Persona B] |
 |   tablas, gráficas, video, main.py                  |
 +-----------------------------------------------------+
```

**El contrato entre A y B es la función `simular(genes, escenario, config, series)`.** Su forma de entrada y salida no se cambia sin avisar. Está detallado en `INTEGRACION_PERSONA_B.md`.

---

## 5. Variables

### 5.1 Genes (variables de decisión, 12 números reales)

| # | Nombre | Qué es | Unidad |
|---|---|---|---|
| 1-8 | `luz_bloque_1` ... `luz_bloque_8` | Intensidad del LED en cada franja de 3 h del día (00-03, ..., 21-24). 0 = apagado. El perfil se repite cada día | µmol fotones m⁻² s⁻¹ |
| 9 | `espesor_cultivo` | Camino óptico del cultivo (determina el autosombreado) | cm |
| 10 | `tasa_dilucion` | Fracción del cultivo que se cosecha y se repone por día | d⁻¹ |
| 11 | `inyeccion_co2` | Flujo de CO₂ inyectado | mL min⁻¹ por litro |
| 12 | `potencia_mezclado` | **Potencia eléctrica** de la aireación por volumen de cultivo | W m⁻³ |

### 5.2 Objetivos (variables a optimizar)

| Campo | Qué mide | Unidad | Dirección |
|---|---|---|---|
| `productividad_biomasa` | Biomasa cosechada por litro y día | g L⁻¹ d⁻¹ | maximizar |
| `energia_por_gramo` | Electricidad (LED + mezclado) por gramo cosechado | kWh g⁻¹ | minimizar |
| `eficiencia_co2` | Fracción del carbono inyectado que termina en biomasa | 0 a 1 | maximizar |
| `estres_luminico` | Exposición acumulada a luz sobre el umbral de fotoinhibición | µmol m⁻² | minimizar |

Además, el simulador devuelve `violacion` (0 = el plan cumple las restricciones; mayor = peor).

**Los objetivos se miden en los últimos `dias_eval` días de la simulación** (por defecto 2 de 10), para no medir el arranque.

---

## 6. El modelo, pieza por pieza

### 6.1 Luz (`src/modelo/luz.py`)
Atenuación de la luz dentro del cultivo con la ley de Lambert-Beer.
```
tau = k · X · L                    (k en m² kg⁻¹, X en g/L = kg/m³, L en m)
I_promedio = I0 · (1 - e^-tau) / tau
I(z) = I0 · e^(-k·X·z)
```
Funciones: `profundidad_optica`, `luz_promedio`, `perfil_luz` (intensidad por profundidad), `fraccion_zona_oscura` (parte del espesor bajo el punto de compensación). Es una atenuación exponencial simple, no la solución de dos flujos del artículo original.

### 6.2 Crecimiento (`src/modelo/crecimiento.py`)
Modelo de Cornet (Farges 2009 y Poughon 2021). La velocidad local depende de la luz absorbida con eficiencia decreciente al saturarse:
```
r = rho_M · phi · Ea · X · (1/L) ∫ K·G/(K+G) dz  ·  f(T)  ·  f_carbono
G(z) = q · e^(-k·X·z)     (solo en la zona iluminada, G > i_comp)
```
La integral tiene forma cerrada, así que no hay bucles y funciona con toda una población a la vez. La zona oscura no crece ni respira (supuesto de Poughon). `factor_temperatura` tiene su máximo en 34.8 °C. Salida en g L⁻¹ h⁻¹.

### 6.3 Energía del LED (`src/modelo/energia.py`)
```
P_LED [W] = q · A / (Γ · η_acople)
```
Γ = eficacia del LED (2.5 µmol/J, valor actual de mercado) y η_acople = fracción de fotones que llega al cultivo (hoy 1.0 supuesto; en el montaje de Farges se estima 0.3 a 0.4). Funciones: `potencia_led`, `energia_led_kwh`, `energia_led_perfil_kwh`.

### 6.4 Química del carbono (`src/modelo/carbono.py`)
Dado el carbono inorgánico disuelto (DIC) y la alcalinidad del medio, calcula el pH, el CO₂ disuelto y el CO₂ de equilibrio con la atmósfera (ecuaciones de Kishi 2020). También el factor de limitación por carbono (Monod). Conectado al simulador desde el 2026-11-28: da el pH para el equilibrio de CO₂ y el factor `f_carbono` del crecimiento. `ph_desde_dic` acepta `centro` e `iteraciones` para arranque en caliente (16 iteraciones, error < 1e-4 de pH); si el residuo indica que la raíz quedó fuera del intervalo, retrocede a bisección completa.

### 6.5 Transferencia de gases y mezclado (`src/modelo/transferencia.py`, HECHO)
Implementado el 2026-11-28 con fuentes F11 a F16 y registrado en `docs/fuentes.md`:
```
U_G  = 0.8 · (P/V) / (rho · g) + U_G_CO2     U_G_CO2 = inyeccion [mL min⁻¹ L⁻¹] / 60000
kLa_O2 = kLa_max · min(U_G, U_sat)/U_sat    kLa_max = 0.0087 s⁻¹, U_sat = 4.2 mm/s
kLa_CO2 = 0.91 · kLa_O2
H_cc = Hcp · R · T                          adimensional; 0.845 a 35 °C
NTU = kLa_CO2 · H_cc · H / U_G              H = altura del panel = 0.5 m
N_neto = G · (y_entrada - y_equilibrio) · (1 - e^-NTU),  G = U_G·P/(R·T)
dDIC/dt = D·(DIC_medio - DIC) + N_neto - consumo_por_crecimiento
energía de mezclado = P/V · volumen · tiempo
```
La ecuación NTU es deducción propia (balance de gas en flujo tapón con líquido bien mezclado), no una cifra copiada. `kLa_max` y `U_sat` siguen siendo `provisional` (decisión D8). Con aire solo la misma fórmula da el intercambio con la atmósfera. El mezclado **no** tiene beneficio de luz en el modelo (fuente F14: integrar la luz exigiría destellos de milisegundos con turbulencia muy costosa).

### 6.5.1 Definición acordada de `eficiencia_co2`
`eficiencia_co2 = min(1, carbono fijado en la biomasa cosechada / carbono inyectado)`. Si no hay inyección, vale 1 (no se pierde nada). La restricción de pH (8.5 a 11) obliga a inyectar lo necesario cuando el medio no basta. **Implementado** el 2026-11-28 con la fracción de carbono seca de la decisión A4 (0.32; sensibilidad hasta 0.506).

### 6.6 Simulador (`src/modelo/simulador.py`)
Une todo. Reactor de panel plano iluminado por una cara, bien mezclado, en quimiostato (cosecha continua):
```
dX/dt  = r(q(t), X, L, T, f_C) - D·X    (Euler explícito, paso dt_h = 0.5 h)
dDIC/dt = D·(DIC_medio - DIC) + N_CO2 - consumo
```
- El perfil de 8 bloques se repite cada día.
- `ConfigSimulacion` (valores por defecto): 10 días, 2 de evaluación, paso 0.5 h, 35 °C, biomasa inicial 0.3 g/L, área 0.1 m², `X_min` 0.1 g/L, `X_max` 2.5 g/L, pH 8.5–11, estrés sobre luz promedio.
- Devuelve `ResultadoSimulacion`: los 4 objetivos, `violacion`, energía del LED y del mezclado, biomasa cosechada, pH y DIC finales, carbono fijado/inyectado/transferido y, si se pide, series de tiempo (incluye DIC y pH).
- `energia_por_gramo = (energía LED + energía mezclado) / (gramos cosechados + delta)` con `delta` > 0 para no dividir entre cero.
- Desde el 2026-11-28 los cuatro objetivos son finitos y los genes de CO₂ y mezclado afectan los resultados; `r.advertencias` lista las limitaciones que quedan (constantes a 25 °C, pH no acoplado al crecimiento, sin inhibición por O₂ ni realce alcalino, mezclado sin beneficio de luz). 100 individuos × 10 días tardan ~0.17–0.27 s (medido).

---

## 7. Parámetros y su confiabilidad

Viven en `config/escenario_base.json`. Cada uno tiene valor, unidad, fuente y estado: **literatura** (verificado en la fuente), **derivado** (calculado de otros) o **provisional** (no confirmado o supuesto).

| Grupo | Parámetro | Valor | Estado |
|---|---|---|---|
| Luz | Ea, Es, b (LED 626 nm) | 225, 609 m²/kg; 0.033 | literatura |
| Luz | k de extinción | 244.3 m²/kg | derivado |
| Luz | punto de compensación | 4.5 µmol m⁻² s⁻¹ | **provisional** (otra cepa) |
| Luz | umbral de inhibición | 150 µmol m⁻² s⁻¹ | **provisional** (no confirmado en el original) |
| Crecimiento | rho_M, K, phi | 0.8; 90 µmol m⁻² s⁻¹; 1.85×10⁻⁹ kg/µmol | literatura |
| Crecimiento | temperatura óptima, pH óptimo | 34.7 °C; 9 ± 1 | literatura |
| Carbono | pK1, pK2, DIC y alcalinidad del medio | 6.38; 9.8; 0.27 y 0.485 mol/L | literatura / derivado |
| Carbono | solubilidad del CO₂ (Hcp) | 3.30×10⁻⁷ mol L⁻¹ Pa⁻¹ | **provisional** (a 25 °C) |
| Carbono | K_TIC | 1×10⁻³ mol C/L | **provisional** |
| Carbono | fracción de carbono en biomasa (base libre de cenizas) | 0.506 | derivado (**conflicto** con 0.32 medido; A4 decide usar el valor seco) |
| Carbono | fracción de carbono en biomasa seca | 0.32 | **provisional** (F10, used in `eficiencia_co2`) |
| Energía | eficacia del LED | 2.5 µmol/J | literatura |
| Energía | acople óptico | 1.0 | **provisional** (supuesto) |
| Gases (hecho) | kLa_max, U_sat, razón CO₂/O₂, eficiencia del soplador, altura, y_CO₂ aire | 0.0087 s⁻¹; 4.2 mm/s; 0.91; 0.8; 0.5 m; 4×10⁻⁴ | kLa_max y U_sat **provisionales** (un reactor / otra cepa); 0.91 y 0.8 de literatura (F11, F14) |

**Fuentes principales** (detalle completo en `docs/fuentes.md`): Farges et al. 2009 (F1), Poughon et al. 2021 (F2), Kishi et al. 2020 (F10), Uyar et al. 2024 (F11), Reyna-Velarde et al. 2010 (F12), López-Hernández et al. 2019 (F13), Norsker et al. 2012 (F14), Zarei et al. 2022 (F15) y Sander 2023 (F16, compilación de constantes de Henry, cotejo del Hcp).

**Datos para validar** (`config/referencia.json`): caso continuo de Farges 2009 (135 µmol, 4 cm, 62.5 h: 0.7 g/L y 0.011 g L⁻¹ h⁻¹) y reactor casero de 10 L (36 W, 0.12 g L⁻¹ d⁻¹, 1.55 g/kWh). Candidato pendiente: reactor cilíndrico de Kishi 2020 y su conversión de CO₂ de 30 a 58 %.

---

## 8. Estructura del repositorio, archivo por archivo

```
spirulux/
  config/        parámetros y datos de referencia (JSON)
  docs/          documentación del equipo
  resultados/    salidas generadas (videos, gráficas); no se sube a Git
  src/
    modelo/      [Persona A] simulador y física del cultivo
    ag/          [Persona B] algoritmo genético
    salidas/     [Persona B] tablas, gráficas, video
  tests/         pruebas automáticas
  main.py        punto de entrada
```

| Archivo | Responsable | Qué hace | Estado |
|---|---|---|---|
| `config/escenario_base.json` | A | Parámetros del modelo con fuente, unidad y estado | Hecho |
| `config/referencia.json` | A | Datos publicados para validar | Hecho |
| `config/reactor.json` | A | Catálogo de reactores (panel plano de 0.5 m y cilindro de Kishi) | Hecho |
| `config/ag.json` | B | Parámetros del AG y límites de los 12 genes | Hecho (2026-11-29) |
| `src/modelo/parametros.py` | A | Carga y valida los JSON; `k_extincion` | Hecho |
| `src/modelo/luz.py` | A | Atenuación de luz | Hecho |
| `src/modelo/crecimiento.py` | A | Crecimiento de Cornet y factor de temperatura | Hecho |
| `src/modelo/energia.py` | A | Energía del LED | Hecho |
| `src/modelo/carbono.py` | A | Química del carbono, pH, limitación | Hecho (conectado) |
| `src/modelo/transferencia.py` | A | U_G, kLa, NTU, absorción y pérdida de CO₂, energía del mezclado | Hecho (2026-11-28) |
| `src/modelo/sensibilidad.py` | A | Análisis OAT de los parámetros provisionales (D8/A5) | Hecho (2026-11-28) |
| `src/modelo/simulador.py` | A | Une todo; dinámica X + DIC; contrato con el AG | Hecho (v1, con carbono y gases) |
| `src/ag/individuo.py` | B | Representación de 12 genes, límites, generación aleatoria | Hecho (2026-11-29) |
| `src/ag/aptitud.py` | B | Aptitud en producto normalizada y balanceada | Hecho (2026-11-29) |
| `src/ag/restricciones.py` | B | Dominio y factibilidad (tolerancia única) | Hecho (2026-11-29) |
| `src/ag/operadores.py` | B | Selección, cruce SBX y mutación polinomial | Hecho (2026-11-29) |
| `src/ag/ag.py` | B | NSGA-II, frente de Pareto, historial y tres mejores distintos | Hecho (2026-11-29) |
| `src/salidas/tablas.py` | B | Tablas del mejor por generación y de los tres mejores | Hecho (2026-11-29) |
| `src/salidas/graficas.py` | B | Evolución, Pareto 2D, perfil de luz y series | Hecho (2026-11-29) |
| `src/salidas/video.py` | B | Video resumen del proceso (MP4 verificado) | Hecho (2026-11-29) |
| `main.py` | B | Ejecución completa y modo rápido medido | Hecho (2026-11-29) |
| `app.py` | B | Interfaz web con fórmula y limitaciones visibles | Hecho (2026-11-29) |
| `tests/test_*.py` | A y B | Pruebas de cada módulo | Ver sección 9 |
| `docs/fuentes.md` | A | Registro de fuentes verificadas | Vigente |
| `docs/CONTEXTO_PROYECTO.md` | A | Este documento | Vigente |
| `docs/REGLAS_DEL_PROYECTO.md` | A | Reglas del equipo | Vigente |
| `docs/FLUJO_DE_TRABAJO.md` | A | Flujo y checklists | Vigente |
| `docs/SENSIBILIDAD.md` | A | Factores, resultados y conclusiones del análisis OAT | Vigente (2026-11-28) |
| `docs/INTEGRACION_PERSONA_B.md` | A | Contrato vigente, cambios del 2026-11-28 y tareas de B | Vigente (2026-11-28) |
| `README.md` | A | Entrada al repositorio; restricciones en notación de conjuntos | Hecho |
| `requirements.txt`, `pytest.ini`, `.gitignore` | A | Dependencias, configuración de pruebas, exclusiones de Git | Hecho |

---

## 9. Estado actual

**Pruebas por archivo** (total verificado: **246**, de las cuales 3 vienen de un caso parametrizado):

| Archivo | Pruebas | Parte |
|---|---|---|
| `test_luz.py` | 17 | A |
| `test_parametros.py` | 25 | A |
| `test_crecimiento.py` | 15 | A |
| `test_validacion.py` | 4 | A |
| `test_energia.py` | 12 | A |
| `test_simulador.py` | 32 | A |
| `test_carbono.py` | 21 | A |
| `test_transferencia.py` | 17 + 3 parametrizadas | A |
| `test_sensibilidad.py` | 8 | A |
| `test_individuo.py` | 12 | B |
| `test_aptitud.py` | 11 | B |
| `test_restricciones.py` | 10 | B |
| `test_operadores.py` | 9 | B |
| `test_config_ag.py` | 11 | B |
| `test_ag.py` | 8 | B |
| `test_tablas.py` | 6 | B |
| `test_graficas.py` | 5 | B |
| `test_video.py` | 5 | B |
| `test_main.py` | 4 | B |
| `test_app.py` | 11 | B |

Suite completa corrida el 2026-11-29: **246 passed in 137.65 s**. Las pruebas que fijaban las limitaciones de carbono/mezclado se actualizaron al implementarlas (C6) y las pruebas de tiempo dejaron de usar umbrales frágiles.

**Resultado de validación vigente:** con las condiciones del experimento de Farges, el modelo da 0.59 g/L y 0.228 g L⁻¹ d⁻¹ contra 0.7 y 0.264 publicados (unos 14 % abajo, conservador). Esa tolerancia (20 %) se fijó después de ver el resultado (C8). El caso del cilindro de Kishi 2020 **no se reproduce** (0.67 g/L y 0.14 g L⁻¹ d⁻¹ contra 1.33–1.42 y 0.27–0.31): queda registrado como pendiente, sin ajustar parámetros para que cuadre (C9).

El detalle de lo hecho y lo pendiente, con casillas, está en `FLUJO_DE_TRABAJO.md`, sección 7.

---

## 10. Decisiones

### Tomadas
| # | Decisión | Quién |
|---|---|---|
| D1 | NSGA-II como motor principal, con la aptitud en producto calculada siempre; modo escalar opcional para dirigir con la fórmula | A |
| D2 | El estrés lumínico se mide sobre la luz promedio que ven las células (cambiable a incidente) | A |
| D3 | Sin vista 3D; objetivo de demo en menos de 30 s, medido de forma completa y con aviso si se excede | A y B (2026-11-29) |
| D4 | Sin finanzas: energía solo en kWh | A |
| D5 | `eficiencia_co2 = min(1, C fijado / C inyectado)`, 1 si no hay inyección | A (2026-11-28) |
| D6 | Altura del panel fija en 0.5 m (límite de 100 mbar del soplador) | A (2026-11-28) |
| D7 | El gen de mezclado es potencia eléctrica por volumen; el mezclado no tiene beneficio de luz | A (2026-11-28) |
| D8 | `kLa_max = 0.0087 s⁻¹` queda `provisional` e incluye análisis de sensibilidad | A (2026-11-28) |
| D9 | A4 resuelta: carbono en biomasa seca = 0.32 (F10) para `eficiencia_co2`; 0.506 se conserva como base libre de cenizas y se reporta la sensibilidad | A (2026-11-28) |
| D10 | A1 cerrada: rangos de los 12 genes en `config/ag.json` (luz 0–400, espesor 2–10, dilución 0.05–0.6, CO₂ 0–2, mezclado 5–100) | A y B (2026-11-29) |
| D11 | A2 cerrada: la aptitud en producto se calcula y reporta siempre; la evolución la dirige NSGA-II (`modo_escalar = false`) | A y B (2026-11-29) |
| D12 | A3 cerrada: ε = 1×10⁻⁶ y 200 planes para estimar la normalización | B (2026-11-29) |

### Abiertas
| # | Tema | Quién decide |
|---|---|---|
| A5 | Valores de diseño provisionales: `X_min`, biomasa inicial, 35 °C, área 0.1 m² | A y B |

---

## 11. Limitaciones conocidas (para decirlas en la presentación)

- Los resultados son de **simulación con parámetros de literatura**. Para recomendar un diseño real harían falta mediciones de laboratorio.
- La validación del crecimiento cubre **un solo punto** (LED rojo, 4 cm, 135 µmol). Fuera de ahí el modelo es una extrapolación; conviene acotar los rangos de los genes.
- **La energía no está validada.** Incluye LED y mezclado, pero depende del acople óptico (supuesto 1.0, real posiblemente 0.3 a 0.4), de la eficacia del LED y del kLa del soplador. En el reactor casero de 10 L (F5) solo se reproduce la contabilidad del LED (0.864 kWh/d); la geometría se derivó del acople supuesto y el modelo sobreestima su productividad (~0.19 contra 0.12 g L⁻¹ d⁻¹).
- El análisis de sensibilidad es OAT sobre un solo plan (no explora interacciones); ver `docs/SENSIBILIDAD.md`.
- El kLa viene de **un solo reactor** y los kLa publicados varían de 0.0018 a 0.0755 s⁻¹ entre diseños.
- Las constantes del carbono están a 25 °C y el cultivo opera a 35 °C.
- **No se modelan:** inhibición por oxígeno, efecto del pH en el crecimiento, aumento químico de la absorción de CO₂ en medio alcalino, ni beneficio de luz intermitente por mezclado.
- Con el estrés medido sobre luz promedio, un cultivo denso se autosombrea y el AG puede aprovechar luz muy alta; lo frena `X_max`.
- La ecuación del NTU es una deducción propia con líquido bien mezclado; `H_cc` usa Hcp a 25 °C aunque el cultivo esté a 35 °C.
- La eficiencia de CO₂ depende de la fracción de carbono en biomasa seca (0.32, provisional); con 0.506 cambia hasta 1.6 veces.
- El caso del cilindro de Kishi no se reproduce y no se usa como validación.

---

## 12. Unidades y glosario

| Término | Significado |
|---|---|
| PPFD o q | Densidad de fotones, µmol m⁻² s⁻¹ |
| X | Concentración de biomasa seca, g/L (= kg/m³) |
| D | Tasa de dilución, d⁻¹ (en el código por hora: D/24) |
| DIC | Carbono inorgánico disuelto, mol C/L |
| Alcalinidad | [HCO₃⁻] + 2[CO₃²⁻] + [OH⁻] - [H⁺], mol/L; se conserva al inyectar CO₂ |
| kLa | Coeficiente volumétrico de transferencia de gas, s⁻¹ |
| U_G | Velocidad superficial del gas (sobre la sección total), m/s |
| vvm | Volumen de gas por volumen de líquido por minuto |
| NTU | Unidades de transferencia, adimensional |
| Quimiostato | Cultivo con entrada y salida continuas a la misma tasa |
| Frente de Pareto | Conjunto de soluciones donde mejorar un objetivo empeora otro |

---

## 13. Cómo ejecutar

```bash
# Una sola vez
python -m venv .venv
.venv\Scripts\activate                # PowerShell; Git Bash: source .venv/Scripts/activate
pip install -r requirements.txt

# Siempre
.venv\Scripts\python -m pytest -q      # todas las pruebas (246 verificado el 2026-11-29)
python -m streamlit run app.py         # interfaz web (dependencia acordada el 2026-11-29, C11)
```

Uso mínimo del simulador:
```python
from src.modelo.parametros import cargar_escenario
from src.modelo.simulador import simular

esc = cargar_escenario()
r = simular(poblacion, esc)     # poblacion: (N, 12)
r.a_matriz()                    # (N, 4) en el orden de OBJETIVOS
r.violacion                     # 0 = factible
```
