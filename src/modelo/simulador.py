"""Simulador del fotobiorreactor: luz, crecimiento, carbono, gases y energía.

CONTRATO CON EL AG (no cambiar sin avisar a la otra persona)
    entrada : genes con forma (N, 12) o (12,), en el orden de NOMBRES_GENES
    salida  : ResultadoSimulacion, con un valor por individuo para cada objetivo

Modelo: reactor de panel plano iluminado por una cara, bien mezclado, en
quimiostato (cosecha continua con dilución D). El perfil de 8 bloques de 3 h se
repite cada día. Los días y las horas son TIEMPO SIMULADO (pasos de dt_h horas).

    dX/dt = r(q(t), X, L, T, f_C) - D*X        [g L⁻¹ h⁻¹]  (Euler explícito)
    dDIC/dt = D*(DIC_medio - DIC) + N_CO2 - consumo      [mol C L⁻¹ h⁻¹]

Los objetivos se calculan sobre los últimos `dias_eval` días. Las constantes de
carbono están a 25 °C y el pH solo restringe (no modifica el crecimiento): ver
`r.advertencias`.
"""
from dataclasses import dataclass, field

import numpy as np

from .carbono import factor_carbono, ph_desde_dic
from .crecimiento import tasa_crecimiento
from .energia import potencia_led
from .luz import luz_promedio
from .parametros import valor
from .transferencia import (
    M_C,
    co2_inyectado_moles,
    energia_mezclado_kwh as energia_mezclado,
    flujo_co2 as transferencia_co2,
    velocidad_superficial_gas,
)

N_BLOQUES = 8
HORAS_POR_BLOQUE = 3.0
NOMBRES_GENES = tuple(
    [f"luz_bloque_{i}" for i in range(1, N_BLOQUES + 1)]
    + ["espesor_cultivo", "tasa_dilucion", "inyeccion_co2", "potencia_mezclado"]
)
OBJETIVOS = ("productividad_biomasa", "energia_por_gramo", "eficiencia_co2", "estres_luminico")

ADVERTENCIAS = (
    "constantes de carbono (pK, Hcp) medidas a 25 C; el cultivo opera a 35 C",
    "no se modela el efecto del pH sobre el crecimiento, solo se restringe su rango",
    "no se modela la inhibicion por oxigeno ni el realce quimico de la absorcion de CO2 en medio alcalino",
    "el mezclado no tiene beneficio de luz (no se modelan destellos por turbulencia)",
)


@dataclass(frozen=True)
class ConfigSimulacion:
    """Entradas de la simulación (las de la propuesta que no son genes).

    X_max = 2.5 g/L: rango máximo usado por Poughon et al. 2021 (registro F2).
    El resto son decisiones de diseño provisionales, ajustables.
    """
    dias: int = 10                 # horizonte simulado
    dias_eval: int = 2             # últimos días sobre los que se miden los objetivos
    dt_h: float = 0.5              # paso de tiempo [h]; debe dividir 3 h
    T_C: float = 35.0              # temperatura del cultivo [°C]
    biomasa_inicial: float = 0.3   # [g/L]
    area_m2: float = 0.1           # área iluminada del panel [m²]
    X_min: float = 0.1             # biomasa mínima (evita el lavado) [g/L]
    X_max: float = 2.5             # biomasa máxima [g/L]
    pH_min: float = 8.5            # rango de pH aceptable (contexto 6.5.1)
    pH_max: float = 11.0
    base_estres: str = "promedio"  # 'promedio' (luz que ve el cultivo) o 'incidente'
    delta_g: float = 1e-6          # evita dividir entre cero en energía por gramo [g]

    def __post_init__(self):
        if self.dt_h <= 0 or abs(HORAS_POR_BLOQUE / self.dt_h - round(HORAS_POR_BLOQUE / self.dt_h)) > 1e-9:
            raise ValueError("dt_h debe ser positivo y dividir exactamente 3 horas")
        if self.dias < 1 or self.dias_eval < 1 or self.dias_eval > self.dias:
            raise ValueError("se requiere 1 <= dias_eval <= dias")
        if self.base_estres not in ("promedio", "incidente"):
            raise ValueError("base_estres debe ser 'promedio' o 'incidente'")
        if min(self.area_m2, self.biomasa_inicial, self.X_min, self.X_max, self.delta_g) <= 0:
            raise ValueError("area, biomasa inicial, limites y delta deben ser positivos")
        if self.X_min >= self.X_max:
            raise ValueError("X_min debe ser menor que X_max")
        if self.pH_min <= 0 or self.pH_max <= self.pH_min:
            raise ValueError("se requiere 0 < pH_min < pH_max")


@dataclass
class ResultadoSimulacion:
    """Un valor por individuo (arreglos de largo N) en cada campo."""
    productividad_biomasa: np.ndarray   # g L⁻¹ d⁻¹   (maximizar)
    energia_por_gramo: np.ndarray       # kWh g⁻¹     (minimizar)
    eficiencia_co2: np.ndarray          # 0-1         (maximizar)
    estres_luminico: np.ndarray         # µmol m⁻²    (minimizar)
    violacion: np.ndarray               # 0 = factible; mayor = peor
    energia_led_kwh: np.ndarray
    energia_mezclado_kwh: np.ndarray
    biomasa_cosechada_g: np.ndarray
    biomasa_final_gL: np.ndarray
    ph_final: np.ndarray                # pH al final de la simulación
    dic_final_mol_L: np.ndarray         # carbono inorgánico disuelto final
    carbono_fijado_mol_L: np.ndarray    # C fijado en la biomasa cosechada (dias_eval)
    co2_inyectado_mol_L: np.ndarray     # CO2 inyectado (dias_eval)
    co2_transferido_mol_L: np.ndarray   # CO2 neto al líquido (dias_eval)
    advertencias: list = field(default_factory=lambda: list(ADVERTENCIAS))
    series: dict = None                 # solo si simular(..., series=True)

    def a_matriz(self):
        """Matriz (N, 4) con los objetivos en el orden de OBJETIVOS."""
        return np.column_stack([getattr(self, nombre) for nombre in OBJETIVOS])


def desempaquetar_genes(genes):
    """Valida los genes y los separa por nombre. Devuelve arreglos de largo N."""
    g = np.atleast_2d(np.asarray(genes, dtype=float))
    if g.ndim != 2 or g.shape[1] != len(NOMBRES_GENES):
        raise ValueError(f"se esperan {len(NOMBRES_GENES)} genes por individuo, llegaron {g.shape[-1]}")
    if not np.all(np.isfinite(g)):
        raise ValueError("los genes deben ser numeros finitos")
    if np.any(g < 0):
        raise ValueError("los genes no pueden ser negativos")
    if np.any(g[:, N_BLOQUES] <= 0):
        raise ValueError("espesor_cultivo debe ser mayor que cero")
    return {
        "luces": g[:, :N_BLOQUES],
        "espesor_cm": g[:, N_BLOQUES],
        "dilucion_d": g[:, N_BLOQUES + 1],
        "co2": g[:, N_BLOQUES + 2],
        "mezclado": g[:, N_BLOQUES + 3],
    }


def simular(genes, escenario, config=None, series=False):
    """Simula el cultivo de cada individuo y devuelve sus objetivos."""
    cfg = config or ConfigSimulacion()
    g = desempaquetar_genes(genes)
    N = g["luces"].shape[0]
    dt = cfg.dt_h

    pasos_dia = int(round(24.0 / dt))
    n_pasos = cfg.dias * pasos_dia
    inicio_eval = n_pasos - cfg.dias_eval * pasos_dia
    pasos_bloque = int(round(HORAS_POR_BLOQUE / dt))
    bloque_de_paso = (np.arange(n_pasos) // pasos_bloque) % N_BLOQUES

    D_h = g["dilucion_d"] / 24.0
    L_cm = g["espesor_cm"]
    volumen_L = cfg.area_m2 * (L_cm / 100.0) * 1000.0
    k = valor(escenario, "luz", "k_extincion")
    i_inhibicion = valor(escenario, "luz", "i_inhibicion")

    altura_m = valor(escenario, "gases", "altura_panel_m")
    dic_medio = valor(escenario, "carbono", "dic_medio")
    alcalinidad = valor(escenario, "carbono", "alcalinidad_medio")
    fraccion_c = valor(escenario, "carbono", "fraccion_carbono_biomasa_seca")
    u_g = velocidad_superficial_gas(g["mezclado"], g["co2"], escenario)

    X = np.full(N, cfg.biomasa_inicial)
    DIC = np.full(N, dic_medio)
    ph = ph_desde_dic(DIC, alcalinidad, escenario)
    cosecha_gL = np.zeros(N)
    energia_led_kwh = np.zeros(N)
    energia_mez_kwh = np.zeros(N)
    estres = np.zeros(N)
    violacion = np.zeros(N)
    c_fijado = np.zeros(N)
    c_inyectado = np.zeros(N)
    c_transferido = np.zeros(N)
    if series:
        s_X = np.zeros((N, n_pasos))
        s_q = np.zeros((N, n_pasos))
        s_Iprom = np.zeros((N, n_pasos))
        s_P = np.zeros((N, n_pasos))
        s_DIC = np.zeros((N, n_pasos))
        s_ph = np.zeros((N, n_pasos))

    rango_ph = cfg.pH_max - cfg.pH_min
    for i in range(n_pasos):
        q = g["luces"][:, bloque_de_paso[i]]
        f_carbono = factor_carbono(DIC, escenario)
        r = tasa_crecimiento(q, X, L_cm, cfg.T_C, escenario, f_carbono=f_carbono)
        I_prom = luz_promedio(q, X, L_cm, k)
        P_led = potencia_led(q, cfg.area_m2, escenario)
        flujo_c = transferencia_co2(DIC, ph, u_g, g["co2"], altura_m, cfg.T_C, escenario)
        consumo_c = r * fraccion_c / M_C                 # g/L/h -> mol C/L/h

        # Restricciones relativas: biomasa en todo momento y pH en [pH_min, pH_max]
        fuera_x = (np.maximum(0.0, cfg.X_min - X) / cfg.X_min
                   + np.maximum(0.0, X - cfg.X_max) / cfg.X_max)
        fuera_ph = (np.maximum(0.0, cfg.pH_min - ph) / rango_ph
                    + np.maximum(0.0, ph - cfg.pH_max) / rango_ph)
        violacion = np.maximum(violacion, fuera_x + fuera_ph)

        if i >= inicio_eval:
            cosecha_gL += D_h * X * dt
            energia_led_kwh += P_led * dt / 1000.0
            energia_mez_kwh += energia_mezclado(g["mezclado"], volumen_L, dt)
            c_inyectado += co2_inyectado_moles(g["co2"], dt, cfg.T_C, escenario)
            c_transferido += flujo_c * dt
            c_fijado += consumo_c * dt
            I_estres = I_prom if cfg.base_estres == "promedio" else q
            estres += np.maximum(0.0, I_estres - i_inhibicion) * dt * 3600.0

        if series:
            s_X[:, i], s_q[:, i], s_Iprom[:, i], s_P[:, i] = X, q, I_prom, P_led
            s_DIC[:, i], s_ph[:, i] = DIC, ph

        DIC = np.maximum(DIC + dt * (D_h * (dic_medio - DIC) + flujo_c - consumo_c), 0.0)
        # Arranque en caliente: el pH cambia poco entre pasos de 0.5 h.
        ph = ph_desde_dic(DIC, alcalinidad, escenario, iteraciones=16, centro=ph)
        X = np.maximum(X + (r - D_h * X) * dt, 0.0)

    cosechado_g = cosecha_gL * volumen_L
    eficiencia = np.where(c_inyectado > 0.0,
                          np.minimum(1.0, c_fijado / np.where(c_inyectado > 0.0, c_inyectado, 1.0)),
                          1.0)
    resultado = ResultadoSimulacion(
        productividad_biomasa=cosecha_gL / cfg.dias_eval,
        energia_por_gramo=(energia_led_kwh + energia_mez_kwh) / (cosechado_g + cfg.delta_g),
        eficiencia_co2=eficiencia,
        estres_luminico=estres,
        violacion=violacion,
        energia_led_kwh=energia_led_kwh,
        energia_mezclado_kwh=energia_mez_kwh,
        biomasa_cosechada_g=cosechado_g,
        biomasa_final_gL=X,
        ph_final=ph,
        dic_final_mol_L=DIC,
        carbono_fijado_mol_L=c_fijado,
        co2_inyectado_mol_L=c_inyectado,
        co2_transferido_mol_L=c_transferido,
    )
    if series:
        resultado.series = {
            "tiempo_h": np.arange(n_pasos) * dt,
            "biomasa": s_X, "luz_incidente": s_q,
            "luz_promedio": s_Iprom, "potencia_led_w": s_P,
            "dic": s_DIC, "ph": s_ph,
        }
    return resultado
