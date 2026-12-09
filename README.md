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

## Consultas individuales en consola

Los siguientes comandos se ejecutan desde Git Bash con el entorno activado. Sirven para verificar cada objetivo y el resultado de la fórmula de aptitud sobre un plan concreto.

Para mostrar los cuatro objetivos y su dirección:

```bash
python -c "from src.modelo.simulador import OBJETIVOS; from src.ag.restricciones import DIRECCIONES_OBJETIVOS; [print(i, OBJETIVOS[i], 'MAXIMIZAR' if DIRECCIONES_OBJETIVOS[i]==1 else 'MINIMIZAR') for i in range(4)]"
```

Para consultar cada objetivo por separado, usa un comando por objetivo.

Objetivo 1, productividad de biomasa, maximizar:

```bash
python -c "import numpy as np; from src.modelo.parametros import cargar_escenario; from src.modelo.simulador import simular; esc=cargar_escenario(); g=np.array([135.]*8+[4.,24/62.5,1.,80.]); print('productividad_biomasa', round(float(simular(g,esc).productividad_biomasa[0]),6))"
```

Objetivo 2, energía por gramo, minimizar:

```bash
python -c "import numpy as np; from src.modelo.parametros import cargar_escenario; from src.modelo.simulador import simular; esc=cargar_escenario(); g=np.array([135.]*8+[4.,24/62.5,1.,80.]); print('energia_por_gramo', round(float(simular(g,esc).energia_por_gramo[0]),6))"
```

Objetivo 3, eficiencia de CO₂, maximizar:

```bash
python -c "import numpy as np; from src.modelo.parametros import cargar_escenario; from src.modelo.simulador import simular; esc=cargar_escenario(); g=np.array([135.]*8+[4.,24/62.5,1.,80.]); print('eficiencia_co2', round(float(simular(g,esc).eficiencia_co2[0]),6))"
```

Objetivo 4, estrés lumínico, minimizar:

```bash
python -c "import numpy as np; from src.modelo.parametros import cargar_escenario; from src.modelo.simulador import simular; esc=cargar_escenario(); g=np.array([135.]*8+[4.,24/62.5,1.,80.]); print('estres_luminico', round(float(simular(g,esc).estres_luminico[0]),6))"
```

Para obtener la aptitud final:

```bash
python -c "import numpy as np; from src.modelo.parametros import cargar_escenario; from src.ag.individuo import cargar_config_ag; from src.ag.aptitud import estimar_rangos_normalizacion, calcular_aptitud_producto; from src.modelo.simulador import simular; esc=cargar_escenario(); cfg=cargar_config_ag(); g=np.array([[135.]*8+[4.,24/62.5,1.,80.]]); r=simular(g,esc); e=estimar_rangos_normalizacion(esc,config_ag=cfg,n_muestras=20); print('aptitud', calcular_aptitud_producto(r.a_matriz(), r.violacion[0], escala=e))"
```
Imprimir semilla y probabilidades :
```bash
python -c "from src.ag.individuo import cargar_config_ag; c=cargar_config_ag(); a=c['algoritmo']; print('semilla', c['semilla']); print('cruce', a['probabilidad_cruce'], 'mutacion', a['probabilidad_mutacion'], 'eta_c', a['eta_cruce'], 'eta_m', a['eta_mutacion'])"

```
Imprimir Reproducctividad :
```bash
python -c "import numpy as np; from src.ag.individuo import crear_rng, generar_poblacion, cargar_config_ag; c=cargar_config_ag(); a=generar_poblacion(3,config_ag=c,rng=crear_rng(42,config_ag=c)); b=generar_poblacion(3,config_ag=c,rng=crear_rng(42,config_ag=c)); print('iguales', bool(np.array_equal(a,b))); print(np.round(a,4))"

```
Imprimir Cruze y mutacion :
```bash
python -c "import numpy as np; from src.ag.individuo import crear_rng, obtener_limites, cargar_config_ag; from src.ag.operadores import cruce_sbx, mutacion_polinomial; c=cargar_config_ag(); li,ls=obtener_limites(c); rng=crear_rng(config_ag=c); p1=np.array([100.]*8+[5.,0.3,1.,50.]); p2=np.array([200.]*8+[7.,0.5,0.,80.]); h1,h2=cruce_sbx(p1,p2,li,ls,0.9,15.0,rng=rng); print('hijo1',np.round(h1,4)); print('hijo2',np.round(h2,4)); y=mutacion_polinomial(h1,li,ls,0.5,20.0,rng=rng); print('mutado',np.round(y,4)); print('cambiaron',np.where(np.abs(y-h1)>1e-12)[0])"

```
Imprimir poda :
```bash
python -c "from src.modelo.parametros import cargar_escenario; from src.ag.ag import ejecutar_ag; r=ejecutar_ag(cargar_escenario(),modo='demo',semilla=42); print('poblacion final', r.poblacion_final.genes.shape); print('frente', len(r.frente_pareto_genes)); print('historial', len(r.historial)); print('mejor apt', round(float(r.historial[-1].mejor_aptitud),2))"

```
imprimir Torneo :
```bash 
python -c "import numpy as np; from src.ag.individuo import crear_rng; from src.ag.operadores import seleccion_torneo_binario; rng=crear_rng(42); rangos=np.array([0,1,1,0]); dist=np.array([np.inf,2.0,5.0,np.inf]); print('ganador', seleccion_torneo_binario(1,2,rangos,dist,rng=rng))"

```

El comando de aptitud usa 20 muestras para que la respuesta sea rápida. El valor configurado por defecto es 200 en `config/ag.json`; cambiar ese número modifica los rangos estimados, pero no la fórmula.

Para mostrar el cálculo real de la aptitud en el código:

```bash
sed -n '99,107p' src/ag/aptitud.py
sed -n '146,151p' src/ag/aptitud.py
```

Las líneas 99 a 107 normalizan y deciden qué objetivos entran como `z` y cuáles como inverso. Las líneas 146 a 151 multiplican los términos y aplican la penalización por violación.

## Consultas adicionales frecuentes
Consultar rango :

```bash
python -c "import numpy as np; from src.modelo.parametros import cargar_escenario; from src.ag.individuo import cargar_config_ag; from src.ag.aptitud import estimar_rangos_normalizacion; from src.modelo.simulador import simular, OBJETIVOS; esc=cargar_escenario(); cfg=cargar_config_ag(); g=np.array([[135.]*8+[4.,24/62.5,1.,80.]]); r=simular(g,esc); obj=r.a_matriz(); e=estimar_rangos_normalizacion(esc,config_ag=cfg,n_muestras=20); eps=1e-6; rango=e.maximos-e.minimos+eps; fraccion=np.clip((obj-e.minimos)/rango,0.0,1.0); z=1.0+9.0*fraccion; [print(OBJETIVOS[i], 'obj',round(float(obj[0,i]),6),'rango',round(float(rango[i]),6),'fraccion',round(float(fraccion[0,i]),6),'z',round(float(z[0,i]),6)) for i in range(4)]"
```
Estas consultas cubren lo que normalmente se pide durante una exposición.

Para mostrar la semilla, el modo demostración y los parámetros de la aptitud:

```bash
python -c "from src.ag.individuo import cargar_config_ag; c=cargar_config_ag(); print('semilla:', c['semilla']); print('demo:', c['modo_demo']); print('epsilon:', c['aptitud']['epsilon']); print('muestras:', c['aptitud']['n_muestras_normalizacion'])"
```

Para imprimir los 12 genes del plan usado en los ejemplos:

```bash
python -c "import numpy as np; from src.modelo.simulador import NOMBRES_GENES; g=np.array([135.]*8+[4.,24/62.5,1.,80.]); [print(NOMBRES_GENES[i], float(g[i])) for i in range(12)]"
```

Para ver la violación y comprobar si el plan es factible:

```bash
python -c "import numpy as np; from src.modelo.parametros import cargar_escenario; from src.modelo.simulador import simular; from src.ag.restricciones import es_factible; esc=cargar_escenario(); g=np.array([135.]*8+[4.,24/62.5,1.,80.]); r=simular(g,esc); print('violacion:',float(r.violacion[0]),'factible:',bool(np.asarray(es_factible(r.violacion))[0]))"
```

Para ver la fracción y el valor `z` de un objetivo, usando productividad como ejemplo:

```bash
python -c "import numpy as np; from src.modelo.parametros import cargar_escenario; from src.ag.individuo import cargar_config_ag; from src.ag.aptitud import estimar_rangos_normalizacion; from src.modelo.simulador import simular; esc=cargar_escenario(); cfg=cargar_config_ag(); g=np.array([[135.]*8+[4.,24/62.5,1.,80.]]); r=simular(g,esc); obj=r.a_matriz()[0]; e=estimar_rangos_normalizacion(esc,config_ag=cfg,n_muestras=20); f=np.clip((obj[0]-e.minimos[0])/(e.maximos[0]-e.minimos[0]+1e-6),0,1); print('objetivo',round(float(obj[0]),6),'min',round(float(e.minimos[0]),6),'max',round(float(e.maximos[0]),6),'fraccion',round(float(f),4),'z',round(float(1+9*f),4))"
```

Para ver el tamaño del frente de Pareto y los tres mejores individuos:

```bash
python -c "from src.modelo.parametros import cargar_escenario; from src.ag.ag import ejecutar_ag; r=ejecutar_ag(cargar_escenario(),modo='demo',semilla=42); print('planes frente:',len(r.frente_pareto_genes)); print('generaciones historial:',len(r.historial)); [print(x['criterio'], round(x['aptitud_producto'],2)) for x in r.mejores_tres]"
```

Para imprimir la comparación contra luz continua y planes aleatorios:

```bash
python -c "from src.modelo.parametros import cargar_escenario; from src.ag.ag import ejecutar_ag; from src.salidas.tablas import tabla_comparativa_baselines; esc=cargar_escenario(); r=ejecutar_ag(esc,modo='demo',semilla=42); print(tabla_comparativa_baselines(r,esc).to_string(index=False))"
```

Para repetir la validación del caso Farges 2009:

```bash
python -c "import numpy as np; from src.modelo.parametros import cargar_escenario, cargar_json; from src.modelo.simulador import simular, ConfigSimulacion; esc=cargar_escenario(); ref=cargar_json('referencia')['farges_2009_continuo']; g=np.array([135.]*8+[4.,24/62.5,0.,0.]); r=simular(g,esc,ConfigSimulacion(dias=40,T_C=36.)); print('modelo X',round(float(r.biomasa_final_gL[0]),3),'publicado',ref['biomasa_salida']['valor']); print('modelo prod',round(float(r.productividad_biomasa[0]),3),'publicado',round(ref['productividad']['valor']*24,3))"
```

Para explicar por qué el estrés lumínico es cero en el plan de ejemplo:

```bash
python -c "import numpy as np; from src.modelo.parametros import cargar_escenario, valor; from src.modelo.luz import luz_promedio; from src.modelo.simulador import simular; esc=cargar_escenario(); g=np.array([135.]*8+[4.,24/62.5,1.,80.]); r=simular(g,esc); X=float(r.biomasa_final_gL[0]); k=valor(esc,'luz','k_extincion'); I=float(luz_promedio(135.,X,4.,k)); print('I_prom',round(I,3),'umbral',valor(esc,'luz','i_inhibicion'),'estres',float(r.estres_luminico[0]))"
```

Los comandos que ejecutan `ejecutar_ag()` tardan unos segundos porque corren la demostración completa del algoritmo.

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
