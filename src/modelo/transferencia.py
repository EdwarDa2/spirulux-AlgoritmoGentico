"""Transferencia de gases, balance de carbono y energía del mezclado.

Fuentes: F11 Uyar et al. 2024 (kLa(CO2) = 0.91 kLa(O2), P/V = rho*g*U_G),
F12 Reyna-Velarde et al. 2010 (kLa_max de un panel plano con espirulina),
F13 Lopez-Hernandez et al. 2019 (saturacion sobre U_sat),
F14 Norsker et al. 2012 (eficiencia del soplador y altura del panel) y
F10 Kishi et al. 2020 (CO2 de equilibrio y composicion del aire).

Modelo: gas en flujo tipo tapon subiendo por un panel de altura H con el
liquido bien mezclado. La fraccion removida del gas es 1 - exp(-NTU), con
NTU = kLa_CO2 * H_cc * H / U_G. H_cc = C_liquido/C_gas en equilibrio, que se
calcula con la solubilidad de Henry del escenario. Con aire solo la misma
formula da la perdida de CO2 hacia la atmosfera.

Unidades: U_G [m s-1], kLa [s-1], H [m], caudal de CO2 [mL min-1 L-1],
flujo de CO2 [mol L-1 h-1], energia [kWh]. Todo funciona con escalares o
arreglos de NumPy (sin bucles sobre individuos).
"""
import numpy as np

from .carbono import pco2_equilibrio_pa
from .parametros import valor

R_GAS_SI = 8.314                 # Pa m3 mol-1 K-1
R_GAS_L = 8314.0                 # Pa L mol-1 K-1 (8.314 * 1000 L/m3)
RHO_AGUA = 1000.0                # kg m-3
GRAVEDAD = 9.81                  # m s-2
KELVIN = 273.15
M_C = 12.011                     # g mol-1
ML_MIN_L_A_M_S = 1.0 / 60000.0   # (1e-6 m3 / 60 s) / 1e-3 m3


def _no_negativo(**valores):
    for nombre, v in valores.items():
        if np.any(np.asarray(v, dtype=float) < 0):
            raise ValueError(f"{nombre} no puede ser negativo")


def caudal_co2_superficial(inyeccion_ml_min_L):
    """U_G aportada por el CO2 inyectado [m s-1] desde mL min-1 L-1."""
    _no_negativo(inyeccion_ml_min_L=inyeccion_ml_min_L)
    return np.asarray(inyeccion_ml_min_L, dtype=float) * ML_MIN_L_A_M_S


def velocidad_superficial_gas(potencia_w_m3, inyeccion_ml_min_L, escenario):
    """Velocidad superficial total del gas [m s-1].

    El soplador convierte una fraccion 'eficiencia_soplador' de la potencia
    electrica (P/V) en trabajo hidraulico: U_G_aire = eta * (P/V) / (rho*g).
    Se suma el caudal de CO2 puro inyectado.
    """
    _no_negativo(potencia_w_m3=potencia_w_m3, inyeccion_ml_min_L=inyeccion_ml_min_L)
    eta = valor(escenario, "gases", "eficiencia_soplador")
    u_aire = eta * np.asarray(potencia_w_m3, dtype=float) / (RHO_AGUA * GRAVEDAD)
    return u_aire + caudal_co2_superficial(inyeccion_ml_min_L)


def kla_oxigeno(u_g, escenario):
    """kLa(O2) [s-1]: crece con U_G y se satura en U_sat (F12, F13)."""
    _no_negativo(u_g=u_g)
    kla_max = valor(escenario, "gases", "kla_max")
    u_sat = valor(escenario, "gases", "u_sat")
    return kla_max * np.minimum(np.asarray(u_g, dtype=float), u_sat) / u_sat


def kla_co2(u_g, escenario):
    """kLa(CO2) [s-1] = 0.91 * kLa(O2) (F11)."""
    return valor(escenario, "gases", "razon_kla_co2_o2") * kla_oxigeno(u_g, escenario)


def coeficiente_henry_adimensional(T_C, escenario):
    """H_cc = C_liquido/C_gas en equilibrio, adimensional.

    Hcp [mol L-1 Pa-1] * R [Pa L mol-1 K-1] * T [K]. Con Hcp = 3.3e-7 y
    35 C da 0.845. Atencion: Hcp esta medido a 25 C (limitacion declarada).
    """
    hcp = valor(escenario, "carbono", "Hcp")
    return hcp * R_GAS_L * (np.asarray(T_C, dtype=float) + KELVIN)


def unidades_transferencia(u_g, kla, altura_m, T_C, escenario):
    """Numero de unidades de transferencia (adimensional)."""
    _no_negativo(u_g=u_g, altura_m=altura_m)
    u = np.asarray(u_g, dtype=float)
    activo = u > 0.0
    u_seguro = np.where(activo, u, 1.0)
    ntu = kla * coeficiente_henry_adimensional(T_C, escenario) * altura_m / u_seguro
    return np.where(activo, ntu, 0.0)


def fraccion_co2_entrada(inyeccion_ml_min_L, u_g, escenario):
    """Fraccion molar de CO2 en el gas que entra (aire + CO2 puro)."""
    u = np.asarray(u_g, dtype=float)
    u_co2 = caudal_co2_superficial(inyeccion_ml_min_L)
    u_aire = np.maximum(u - u_co2, 0.0)
    y_aire = valor(escenario, "gases", "y_co2_aire")
    total = np.where(u > 0.0, u, 1.0)
    y = (u_aire * y_aire + u_co2) / total
    return np.where(u > 0.0, y, y_aire)


def flujo_co2(dic, ph, u_g, inyeccion_ml_min_L, altura_m, T_C, escenario):
    """CO2 transferido al liquido [mol C L-1 h-1]; negativo = perdida al aire.

    El flujo masico de gas por seccion es G = U_G * P / (R*T) [mol m-2 s-1].
    La cantidad removida del gas es G*(y_entrada - y_equilibrio)*(1-exp(-NTU)).
    Se divide entre la altura del panel para pasar a mol m-3 s-1 y se
    multiplica por 3.6 (3600 s/h entre 1000 L/m3) para llegar a mol L-1 h-1.
    """
    _no_negativo(dic=dic, u_g=u_g, inyeccion_ml_min_L=inyeccion_ml_min_L,
                 altura_m=altura_m)
    u = np.asarray(u_g, dtype=float)
    activo = u > 0.0
    presion = valor(escenario, "gases", "presion_atm_pa")
    y_equilibrio = pco2_equilibrio_pa(dic, ph, escenario) / presion
    y_entrada = fraccion_co2_entrada(inyeccion_ml_min_L, u, escenario)
    ntu = unidades_transferencia(u, kla_co2(u, escenario), altura_m, T_C, escenario)
    flujo_gas = u * presion / (R_GAS_SI * (T_C + KELVIN))       # mol m-2 s-1
    por_area = flujo_gas * (y_entrada - y_equilibrio) * (-np.expm1(-ntu))
    por_volumen = por_area / altura_m * 3.6                     # mol L-1 h-1
    return np.where(activo, por_volumen, 0.0)


def energia_mezclado_kwh(potencia_w_m3, volumen_L, horas):
    """Energia electrica del soplador [kWh] = (P/V) [W m-3] * V [m3] * h / 1000."""
    _no_negativo(potencia_w_m3=potencia_w_m3, volumen_L=volumen_L, horas=horas)
    volumen_m3 = np.asarray(volumen_L, dtype=float) / 1000.0
    return np.asarray(potencia_w_m3, dtype=float) * volumen_m3 * np.asarray(horas, dtype=float) / 1000.0


def co2_inyectado_moles(inyeccion_ml_min_L, horas, T_C, escenario):
    """Moles de CO2 puro inyectados por litro de cultivo en 'horas'."""
    _no_negativo(inyeccion_ml_min_L=inyeccion_ml_min_L, horas=horas)
    presion = valor(escenario, "gases", "presion_atm_pa")
    volumen_molar_L = R_GAS_L * (T_C + KELVIN) / presion          # L mol-1
    moles_por_ml = 1.0 / (volumen_molar_L * 1000.0)
    return (np.asarray(inyeccion_ml_min_L, dtype=float) * moles_por_ml
            * 60.0 * np.asarray(horas, dtype=float))
