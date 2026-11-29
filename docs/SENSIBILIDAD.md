# Análisis de sensibilidad del modelo (Persona A)

- **Fecha:** 2026-11-28
- **Método:** uno a uno (OAT): se varía un parámetro a la vez y se comparan los campos de `ResultadoSimulacion` contra una simulación base. No es un análisis global ni una calibración; muestra dirección y magnitud local alrededor del plan elegido.
- **Código:** `src/modelo/sensibilidad.py`. **Pruebas:** `tests/test_sensibilidad.py`.
- **Plan base:** 8 bloques de 135 µmol m⁻² s⁻¹, espesor 4 cm, dilución 0.384 d⁻¹, CO₂ 1 mL min⁻¹ L⁻¹, mezclado 80 W m⁻³; 10 días simulados, 2 de evaluación, 35 °C, área 0.1 m².

## Fuentes de los factores (R1)

| Parámetro | Valores probados | Origen |
|---|---|---|
| `gases.kla_max` | 0.00183 – 0.0757 s⁻¹ (0.21× a 8.7× el valor usado) | F11 (texto completo): 13 reactores, kLa de 0.0018 a 0.0755 s⁻¹, desviación estándar tan grande como la media |
| `carbono.fraccion_carbono_biomasa_seca` | 0.32 y 0.506 | F10 (32 ± 4 % en peso seco) y F1 (50.6 % base libre de cenizas); conflicto A4 |
| `energia.acople_optico` | 1.0, 0.4, 0.3 | F9: estimación propia 0.33–0.41 para el montaje de Farges; hoy se supone 1.0 |
| `carbono.K_TIC` | 1×10⁻⁴ y 1×10⁻² mol C L⁻¹ | F10/F2: los autores advierten que no hay valores confiables; se prueba ±10× |
| `config.T_C` | 25 y 40 °C | F2: óptimo 34.7 °C; F5: reactor casero a temperatura ambiental no controlada |
| `config.X_min`, `biomasa_inicial`, `area_m2` | 0.05/0.2 g L⁻¹, 0.1/0.5 g L⁻¹, 0.05/1.0 m² | Decisiones de diseño A5, sin fuente experimental |

## Resultados

Cambio relativo máximo observado por parámetro y campo (los valores son del plan base; el signo indica la dirección del cambio).

| Parámetro | Campo | Valor que más mueve | Base | Resultado | Cambio |
|---|---|---|---|---|---|
| `gases.kla_max` | `ph_final` | 0.00183 s⁻¹ | 9.841 | 10.181 | +0.34 unidades de pH |
| `gases.kla_max` | `productividad_biomasa` | 0.00183 s⁻¹ | 0.22594 | 0.22586 | −0.037 % |
| `gases.kla_max` | `eficiencia_co2` | 0.00183 s⁻¹ | 0.10742 | 0.10738 | −0.038 % |
| `carbono.fraccion_carbono_biomasa_seca` | `eficiencia_co2` | 0.506 | 0.10742 | 0.16986 | +58.1 % |
| `carbono.K_TIC` | `productividad_biomasa` | 0.01 mol L⁻¹ | 0.22594 | 0.21983 | −2.7 % |
| `energia.acople_optico` | `energia_por_gramo` | 0.3 | 0.1519 | 0.4865 | +220 % |
| `config.T_C` | `productividad_biomasa` | 25 °C | 0.22594 | 0.12057 | −46.6 % |
| `config.T_C` | `energia_por_gramo` | 25 °C | 0.1519 | 0.28465 | +87.4 % |
| `config.biomasa_inicial` | `productividad_biomasa` | 0.1 g L⁻¹ | 0.22594 | 0.22209 | −1.7 % |
| `config.area_m2` | `energia_por_gramo` | 0.05 m² | 0.1519 | 0.1519 | ~0 % (se cancela) |
| `config.X_min` | todos | 0.05 g L⁻¹ | — | — | 0 % en este plan |

## Conclusiones para el informe

1. **`kLa_max` (D8) no controla los objetivos en este plan**, pero sí desplaza el pH entre 9.76 y 10.18 (más de 0.3 unidades con el extremo bajo). Su efecto aparece en la distancia a la restricción de pH y en planes con mucha inyección, no en la productividad ni en la eficiencia.
2. **La decisión A4 domina la eficiencia de CO₂** (±58 % entre 0.32 y 0.506). Es el parámetro más sensible del objetivo de carbono y debe presentarse con su incertidumbre.
3. **El acople óptico es el mayor riesgo de la energía**: pasar de 1.0 a 0.3 triplica la energía del LED por gramo. Por eso no se presentan ahorros energéticos como cifras validadas (C9).
4. **La temperatura es crítica** (−47 % de productividad a 25 °C frente a 35 °C), aunque el caso validado (Farges) esté a 36 °C; el reactor casero de F5 opera a temperatura ambiental no controlada.
5. **Área y biomasa inicial son decisiones de diseño poco sensibles** en el plan base, pero el análisis es local: en un plan con lavado, `X_min` sí activa la restricción.

Limitación del análisis: OAT sobre un solo plan; no explora interacciones entre parámetros. Para el frente de Pareto conviene repetirlo en los tres mejores individuos.
