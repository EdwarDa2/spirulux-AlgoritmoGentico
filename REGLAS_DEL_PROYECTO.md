# SpiruLux: reglas del proyecto

- **Actualizado:** 2026-11-28
- **Aplica a:** Persona A, Persona B y cualquier asistente (por ejemplo Claude) que trabaje con el equipo.
- **Cómo se usa:** si una regla estorba, se discute y se cambia aquí. No se rompe en silencio.

Hay dos tipos de reglas. Las **acordadas** las pidió el equipo de forma explícita. Las **convenciones técnicas** se adoptaron durante el desarrollo para evitar errores y se pueden revisar.

---

## Parte 1. Reglas acordadas

### R1. Toda información consultada se guarda con su fuente y se verifica

Cada vez que se consulta información (parámetros, fórmulas, datos, cifras) se hace lo siguiente:

1. **Se registra** en `docs/fuentes.md`: identificador, fuente, enlace, qué dato se tomó, hasta dónde se leyó, cómo se verificó y qué estado tiene.
2. **Se verifica** antes de usarla en el código, con al menos uno de estos métodos:
   - leer la fuente original completa y no solo un resumen;
   - contrastar con una segunda fuente independiente;
   - recalcular el dato o reproducir una cifra que la propia fuente reporta.
3. **Se marca el nivel de lectura:** texto completo, solo resumen o solo extracto.
4. **Se anotan los conflictos** entre fuentes (por ejemplo, 50.6 % contra 32 % de carbono en la biomasa) en lugar de elegir en silencio.
5. **Si no se puede confirmar, el parámetro es `provisional`.** Un dato no verificado nunca entra como `literatura`.
6. **Se cita el artículo original** en el informe y la presentación, no al asistente que ayudó a encontrarlo.

**Estados de un parámetro en `config/escenario_base.json`:**

| Estado | Significa |
|---|---|
| `literatura` | Verificado en la fuente indicada |
| `derivado` | Calculado a partir de otros valores verificados |
| `provisional` | Supuesto, de otra cepa o condición, o no confirmado en el original |

### R2. Cada funcionalidad se entrega con pruebas, commits pequeños y un resumen

1. Código **y** pruebas, juntos.
2. Las pruebas se corren **antes** de cada commit.
3. **Commits pequeños:** uno por paso lógico, con mensaje claro.
4. Al terminar cada funcionalidad se escribe un **resumen corto** con: qué se hizo, si está correcto (y con qué evidencia), límites, y qué queda pendiente.

### R3. Cuando algo depende de la otra persona, se genera una guía de integración

Al terminar las pruebas de una funcionalidad, si hay partes que debe construir o conectar la otra persona, se genera o actualiza un `.md` con **todo** lo que le falta hacer para integrar su parte con la nuestra. El documento vigente es `docs/INTEGRACION_PERSONA_B.md`.

### R4. La propuesta del profesor no se modifica

- La propuesta ya entregada **no se cambia**. El código la respeta y además cumple lo que piden las diapositivas.
- **La fórmula de aptitud pedida por el profesor debe aparecer en el código.** Se calcula siempre, aunque el motor principal sea NSGA-II.
- Lo que se escriba en documentos propios (README, informe) no puede contradecir la propuesta.

### R5. Debe ser presentable y rápido

- La demostración ante el profesor corre completa en **menos de 30 segundos** (modo demo).
- Sin cálculos prolongados: los días y las horas del cultivo son tiempo simulado.
- Sin vista 3D.

### R6. Se empieza por lo que no afecta al resto ni causa errores futuros

- Se construyen primero las piezas independientes y estables, y se dejan para después las que dependen de datos aún no verificados.
- **No se dejan valores de relleno que produzcan números falsos sin avisar.** Si algo no está modelado, se dice (ver C6).

---

## Parte 2. Convenciones técnicas

### C1. Contrato del simulador
La forma de entrada y de salida de `simular(...)` no cambia sin avisar a la otra persona. Se pueden **agregar** campos; no quitar ni renombrar. Cambios al contrato se anotan en `INTEGRACION_PERSONA_B.md`.

### C2. Parámetros en archivos, no en el código
Todo número del modelo que venga de una fuente vive en `config/*.json` con valor, unidad, fuente y estado. En el código solo se leen con `valor(esc, seccion, nombre)`. Los valores de diseño (por ejemplo `X_min`) viven en `ConfigSimulacion` con un comentario que los marca como provisionales.

### C3. Unidades explícitas
Cada función documenta las unidades de sus entradas y salidas. Los nombres de variables son descriptivos, en español y en `snake_case` (`productividad_biomasa`, no `P_x`). Los factores de conversión (cm a m, d⁻¹ a h⁻¹, s a h) se escriben a la vista.

### C4. Tiempo simulado, vectorizado
La simulación avanza en pasos `dt_h` y trabaja con **toda la población a la vez** (arreglos de NumPy). No se programan bucles sobre individuos. Los resultados son deterministas: misma entrada, misma salida; las semillas aleatorias se fijan.

### C5. Entradas inválidas se rechazan
Valores negativos, no finitos o de cantidad incorrecta lanzan `ValueError` con un mensaje claro. No se corrigen en silencio.

### C6. Lo no modelado se declara
- Los objetivos que no se pueden calcular devuelven **NaN** (no un valor inventado).
- Las limitaciones vigentes viajan en `r.advertencias`.
- Una prueba **fija** cada limitación vigente (por ejemplo, que el CO₂ aún no afecta los resultados). Al implementar la pieza, esa prueba falla a propósito y se actualiza.

### C7. Las pruebas comprueban física, no solo código
Además de casos de borde y errores, se prueban: valores calculados a mano, monotonía (más luz da más crecimiento hasta saturar), conservación y cotas físicas, consistencia entre módulos, convergencia al reducir el paso de tiempo y reproducción de datos publicados.

### C8. Las tolerancias de validación se documentan
Si una tolerancia se fija **después de ver el resultado**, se dice. No se presenta como predicción a ciegas.

### C9. Resultados con honestidad
- Los resultados son **de simulación con parámetros de literatura**. No se presentan como mediciones.
- No se presentan cifras de ahorro de energía mientras dependan de supuestos sin validar (acople óptico, eficacia del LED).
- Toda limitación conocida se menciona en el informe (ver `CONTEXTO_PROYECTO.md`, sección 11).

### C10. Sin finanzas
La energía se reporta en kWh. No hay tarifas, costos ni análisis económico.

### C11. Dependencias
Solo las de `requirements.txt` (NumPy, pandas, matplotlib, imageio, imageio-ffmpeg, pytest). Agregar una dependencia nueva se acuerda entre los dos y se anota.

### C12. Git
- **Ramas:** una por módulo o tarea. Formato `area/tema`, por ejemplo `modelo/carbono`, `ag/aptitud`, `salidas/video`, `docs/reglas`.
- **Commits:** en español, en presente y específicos, por ejemplo `Agrega energia del LED con pruebas`. Un commit por paso lógico.
- **`main`** solo recibe código con **todas las pruebas en verde** y revisado por la otra persona.
- Los resultados generados (`resultados/`) no se suben, salvo que se acuerde.

### C13. Quién toca qué
- **Persona A:** `src/modelo/`, `config/` (salvo `ag.json`), `docs/` y las pruebas de su código.
- **Persona B:** `src/ag/`, `src/salidas/`, `main.py`, `config/ag.json` y las pruebas de su código.
- Si necesitas cambiar algo en el área del otro, se lo pides; no lo editas directamente.

### C14. Fechas
Los registros llevan la fecha real de la consulta o del cambio (formato AAAA-MM-DD).

---

## Parte 3. Reglas para trabajar con un asistente 

Cuando el asistente participa:
1. Antes de usar un dato de una fuente, la lee y la registra (R1). Si solo vio un resumen, lo dice.
2. Prueba el código que entrega antes de dárselo al equipo y dice qué verificó y qué no pudo verificar.
3. Si hay un conflicto entre fuentes o un resultado que no coincide con lo esperado, **lo informa** en vez de ajustar el código para que "cuadre".
4. No inventa valores para rellenar huecos; marca el hueco.
5. Al terminar cada funcionalidad da el resumen de R2.
6. Si algo depende de la otra persona, genera la guía de R3.
