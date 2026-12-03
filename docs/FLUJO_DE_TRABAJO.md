# SpiruLux: flujo de trabajo y checklist

- **Actualizado:** 2026-11-28
- **Reglas vigentes:** `REGLAS_DEL_PROYECTO.md`. Si algo aquí las contradice, se corrige aquí.
- **Estado del código:** ver `CONTEXTO_PROYECTO.md` (sección 9) y `INTEGRACION_PERSONA_B.md`.

## 1. Flujo de cada funcionalidad

1. Leer la fuente y registrarla en `docs/fuentes.md` con identificador, enlace, dato tomado, nivel de lectura, verificación y estado (R1). Si no se confirma: `provisional`. Los conflictos se anotan, no se esconden.
2. Escribir los parámetros nuevos en `config/*.json` con valor, unidad, fuente y estado (C2). En el código solo se leen con `valor(esc, seccion, nombre)`.
3. Implementar la función en `src/modelo/` con unidades explícitas, nombres en español y `snake_case`, vectorizada y determinista (C3/C4).
4. Escribir las pruebas **juntas** con el código (R2). Además de casos de borde: valores a mano, monotonía, conservación, cotas, consistencia entre módulos, convergencia del paso de tiempo y reproducción de datos publicados (C7).
5. Correr `python -m pytest -q` antes de terminar. Si una prueba fijaba una limitación ya resuelta, se actualiza a propósito (C6).
6. Si la otra persona debe conectar algo, actualizar `docs/INTEGRACION_PERSONA_B.md` (R3).
7. Commits pequeños en español con `area/tema` por rama (C12). **Los commits los hace el usuario**, no el asistente.
8. Al terminar, resumen corto: qué se hizo, con qué evidencia, límites y qué queda pendiente (R2).

## 2. Convenciones que se revisan en cada revisión

- El contrato de `simular()` solo se extiende, nunca se rompe (C1).
- Entradas inválidas lanzan `ValueError` con mensaje claro (C5).
- Lo no modelado devuelve NaN o se declara en `r.advertencias`; nunca se inventa un valor (C6/C9).
- Tolerancias de validación: si se fijaron después de ver el resultado, se dice (C8).
- Sin finanzas: energía solo en kWh (C10). Sin dependencias nuevas sin acuerdo (C11): `streamlit` se acordó el 2026-11-29 para la interfaz `app.py` de la Persona B y se añadió a `requirements.txt`.
- Demo completa < 30 s, sin vista 3D (R5).

## 3. Checklist por módulo

### Modelo (Persona A)

- [x] `parametros.py`: carga y validación de JSON; `k_extincion`.
- [x] `luz.py`: atenuación, promedio, perfil, zona oscura.
- [x] `crecimiento.py`: Cornet, temperatura, forma cerrada.
- [x] `energia.py`: LED y perfil por bloques.
- [x] `carbono.py`: fracciones, pH (bisección con arranque en caliente), Henry, Monod.
- [x] `transferencia.py`: U_G, kLa, NTU, flujo de CO₂, energía del mezclado, moles inyectados.
- [x] `simulador.py`: dinámica X + DIC, cuatro objetivos, violación, series.
- [x] `config/escenario_base.json`: parámetros con fuente/estado; sección `gases` y fracción de carbono seca.
- [x] `config/reactor.json`: catálogo de reactores (panel plano y cilindro de Kishi).
- [x] `config/referencia.json`: Farges, reactor casero y Kishi (pendiente de validación).
- [x] `docs/fuentes.md`: F1–F19 (incluye NSGA-II, SBX y mutación polinomial), conflicto de carbono decisión A4, verificaciones del 2026-11-28 y 2026-11-29.
- [x] Sensibilidad OAT de `kLa_max` y de los provisionales (D8/A5): `src/modelo/sensibilidad.py`, `docs/SENSIBILIDAD.md` y 8 pruebas.
- [x] Validación de energía contra el reactor casero de 10 L (F5): solo la contabilidad LED (0.864 kWh/d); la geometría es derivada y la productividad no se reproduce, así que no se reclama validación de kWh/g.

### Algoritmo y salidas (Persona B)

- [x] `individuo.py`, `aptitud.py`, `restricciones.py`, `operadores.py`, `ag.py`.
- [x] `tablas.py`, `graficas.py`, `video.py`, `main.py`, `app.py`, `config/ag.json`.
- [x] A1 (límites en `ag.json`), A2 (aptitud en producto calculada siempre) y A3 (normalización y ε) implementados con pruebas.

## 4. Estado de las pruebas

Ver `CONTEXTO_PROYECTO.md` sección 9 para el conteo vigente. Cada módulo nuevo entra con su archivo `tests/test_*.py`. La suite completa se corre con:

```bash
.venv\Scripts\python -m pytest -q
```
