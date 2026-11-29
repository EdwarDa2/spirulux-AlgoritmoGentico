# Guía de integración para la Persona B

- **Actualizado:** 2026-11-28
- **Responsable de esta guía:** Persona A (regla R3)
- **Archivos de B:** `src/ag/`, `src/salidas/`, `main.py`, `config/ag.json` y sus pruebas. No editar `src/modelo/`, `config/escenario_base.json`, `config/reactor.json` ni `docs/` sin pedirlo (C13).

## 1. Contrato con el simulador (C1)

```python
from src.modelo.parametros import cargar_escenario
from src.modelo.simulador import simular, ConfigSimulacion, NOMBRES_GENES, OBJETIVOS

esc = cargar_escenario()                 # config/escenario_base.json
r = simular(poblacion, esc)              # poblacion: (N, 12) o (12,)
M = r.a_matriz()                         # (N, 4), columnas en orden OBJETIVOS
```

**Genes (12 reales, en este orden):** `luz_bloque_1..8` [µmol m⁻² s⁻¹], `espesor_cultivo` [cm], `tasa_dilucion` [d⁻¹], `inyeccion_co2` [mL min⁻¹ L⁻¹], `potencia_mezclado` [W m⁻³]. Los genes no pueden ser negativos y el espesor debe ser > 0; `ValueError` si no (C5).

**Objetivos (`OBJETIVOS`):**

| Campo | Unidad | Dirección |
|---|---|---|
| `productividad_biomasa` | g L⁻¹ d⁻¹ | maximizar |
| `energia_por_gramo` | kWh g⁻¹ | minimizar |
| `eficiencia_co2` | 0–1 | maximizar |
| `estres_luminico` | µmol m⁻² | minimizar |

**Otros campos de `ResultadoSimulacion`:** `violacion` (0 = factible; suma de excesos relativos de biomasa y pH), `energia_led_kwh`, `energia_mezclado_kwh`, `biomasa_cosechada_g`, `biomasa_final_gL`, `ph_final`, `dic_final_mol_L`, `carbono_fijado_mol_L`, `co2_inyectado_mol_L`, `co2_transferido_mol_L`, `advertencias` (limitaciones vigentes) y `series` (solo con `series=True`; claves `tiempo_h`, `biomasa`, `luz_incidente`, `luz_promedio`, `potencia_led_w`, `dic`, `ph`). Se pueden **agregar** campos, no quitar ni renombrar (C1).

**Propuesta de límites de genes para `config/ag.json` (A1, pendiente de acuerdo con B):** luz 0–400, espesor 2–10, dilución 0.05–0.6, CO₂ 0–2, mezclado 5–100. Fuera de esos rangos el modelo es extrapolación (validación cubre un solo punto, Farges 2009).

## 2. Cambios de comportamiento el 2026-11-28 (importante para B)

- `eficiencia_co2` **ya no es NaN**: es `min(1, C_fijado/C_inyectado)`, o 1 si no hay inyección (D5). El carbono fijado usa `fraccion_carbono_biomasa_seca = 0.32` (decisión A4; sensibilidad hasta 0.506).
- `inyeccion_co2` y `potencia_mezclado` **sí afectan** a la productividad, la eficiencia y la energía: hay balance de DIC, transferencia gas–líquido, limitación por carbono y energía del soplador.
- `energia_por_gramo` incluye **LED + mezclado**.
- La restricción de **pH 8.5–11** entra en `violacion` (además de `X_min`–`X_max`). Inyectar demasiado CO₂ baja el pH y vuelve infactible un plan.
- `r.advertencias` ya no dice que el carbono falta: ahora lista cuatro limitaciones reales (constantes a 25 °C, pH no acoplado al crecimiento, sin inhibición por O₂ ni realce alcalino, mezclado sin beneficio de luz).
- Rendimiento medido: 100 individuos × 10 días en ~0.17–0.27 s. La demo de 30 s (R5) es alcanzable; medirla con `main.py`.

## 3. Lo que debe construir B

1. `src/ag/individuo.py`: representación de 12 genes, límites desde `config/ag.json`, inicialización aleatoria con semilla fija.
2. `src/ag/aptitud.py`: la **fórmula de producto del profesor aparece siempre** (R4): normalizar cada objetivo a un rango positivo, usar inversos para las minimizaciones, ε > 0 para evitar división entre cero. Pendiente A2/A3: si esa fórmula dirige la evolución o solo se reporta, y el valor de ε.
3. `src/ag/restricciones.py`: dominio de genes y uso de `r.violacion` (penalización o filtro).
4. `src/ag/operadores.py`: selección, cruce y mutación para variables reales.
5. `src/ag/ag.py`: NSGA-II como motor principal (frente de Pareto), modo escalar opcional, historial por generación y mejores individuos. Semillas fijas (C4).
6. `src/salidas/`: tablas (mejor por generación, tres mejores), gráficas (evolución, Pareto 2D, perfil de luz, biomasa, DIC/pH y balances) y video resumen. Sin vista 3D (R5).
7. `main.py`: ejecución completa y modo demo < 30 s; comparación contra luz continua y contra soluciones aleatorias (propuesta del profesor).
8. Pruebas de cada módulo (R2) y commits pequeños: el usuario hará los commits, no el asistente.

## 4. Decisiones abiertas que requieren B o el profesor

| ID | Tema |
|---|---|
| A1 | Cerrar los rangos de los 12 genes (`config/ag.json`). A propuso los de la sección 1. |
| A2 | Si la fórmula del producto dirige la evolución o solo se reporta. |
| A3 | Valor de ε y tamaño de la muestra de normalización de la aptitud. |

Cualquier cambio al contrato de `simular()` se anota aquí antes de hacerlo (C1/R3).
