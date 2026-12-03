# Guía de integración para la Persona B

- **Actualizado:** 2026-11-29 (integración completada)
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

**Límites de genes ya cerrados en `config/ag.json` (A1):** luz 0–400, espesor 2–10, dilución 0.05–0.6, CO₂ 0–2, mezclado 5–100. Fuera de esos rangos el modelo es extrapolación (validación cubre un solo punto, Farges 2009). El simulador acepta tanto `(N,12)` como un vector `(12,)`.

## 2. Cambios de comportamiento el 2026-11-28 (importante para B)

- `eficiencia_co2` **ya no es NaN**: es `min(1, C_fijado/C_inyectado)`, o 1 si no hay inyección (D5). El carbono fijado usa `fraccion_carbono_biomasa_seca = 0.32` (decisión A4; sensibilidad hasta 0.506).
- `inyeccion_co2` y `potencia_mezclado` **sí afectan** a la productividad, la eficiencia y la energía: hay balance de DIC, transferencia gas–líquido, limitación por carbono y energía del soplador.
- `energia_por_gramo` incluye **LED + mezclado**.
- La restricción de **pH 8.5–11** entra en `violacion` (además de `X_min`–`X_max`). Inyectar demasiado CO₂ baja el pH y vuelve infactible un plan.
- `r.advertencias` ya no dice que el carbono falta: ahora lista cuatro limitaciones reales (constantes a 25 °C, pH no acoplado al crecimiento, sin inhibición por O₂ ni realce alcalino, mezclado sin beneficio de luz).
- Rendimiento medido: 100 individuos × 10 días en ~0.17–0.27 s. El modo rápido se mide completo (optimización + tablas + gráficas + video); si supera el objetivo, se avisa en lugar de afirmar cumplimiento.

## 3. Lo que construyó B (ya integrado)

1. `src/ag/individuo.py`: representación de 12 genes, límites desde `config/ag.json`, inicialización aleatoria con semilla fija y validación de tipos.
2. `src/ag/aptitud.py`: fórmula en producto siempre calculada; términos normalizados en `[1,10]`, minimizaciones como `10/(z+ε)`, ε = 1×10⁻⁶ y penalización por `violacion`.
3. `src/ag/restricciones.py`: dominio de genes y uso de `r.violacion` con una sola tolerancia de factibilidad.
4. `src/ag/operadores.py`: selección, cruce SBX y mutación polinomial con RNG determinista.
5. `src/ag/ag.py`: NSGA-II con frente de Pareto, tres mejores distintos, historial por generación y resultado final coherente con la población seleccionada.
6. `src/salidas/`: tablas, gráficas de evolución/Pareto 2D/perfil de luz/series y video MP4. Sin vista 3D.
7. `main.py` y `app.py`: ejecución completa y vista web, con la expresión de la aptitud y las limitaciones visibles.
8. Pruebas de cada módulo; los commits los hace el usuario.

## 4. Decisiones ya cerradas

| ID | Decisión |
|---|---|
| A1 | Rangos de los 12 genes fijados en `config/ag.json` (sección 1). |
| A2 | La fórmula en producto se calcula y reporta siempre; la evolución la dirige NSGA-II (`modo_escalar = false`). |
| A3 | ε = 1×10⁻⁶ y muestra de normalización de 200 planes. |

Cualquier cambio al contrato de `simular()` se anota aquí antes de hacerlo (C1/R3).
