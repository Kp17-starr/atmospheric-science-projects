import numpy as np


def calculate_tau_gl(p, t_k, LWC, ICNC, veloc ,Diam):
    """
    计算冰晶形成时间 (Glaciation Time)

    参数:
    p : float or array-like   - 压强 [hPa]
    T : float or array-like   - 温度 [K]
    LWC : float or array-like - 液态水含量 [g/m³]
    ICNC : float or array-like  - 冰核浓度 [L-1]

    返回:
    tau_gl : float or array-like - 冰晶形成时间 [秒]
    """
    # 常数定义
    p0 = 1013.25  # 参考压强 [hPa]
    T0 = 273.15  # 参考温度 [K]
    Li = 2838000  # 冰的升华潜热 [J/kg]
    Rv = 461.5  # 水汽的气体常数 [J/(kg·K)]
    rou_i = 920  # 冰的密度 [kg/m³]
    c = 1  # 形状因子
    LWC = LWC * 10 ** (-3)
    ICNC = ICNC * 10 ** (3)
    R = 287.05  # 干燥空气的气体常数 J/(kg·K)
    cpd = 999.6  # J/(kg*K),假设比热容与温度线性变化

    # Step 1: 计算空气热扩散系数 Dv [m²/s]
    Dv = 0.211 * (p0 / p) * (t_k / T0) ** 1.94 * 1e-4

    # Step 2: 计算冰面饱和水汽压 Ei [Pa]
    t_c = t_k - 273.15  # 温度转换为摄氏度
    a_ice, b_ice = 9.5, 265.5
    Ei = 6.1078 * 10 ** (a_ice * t_c/ (b_ice + t_c)) * 100  # 冰面

    # Step 3: 计算水面饱和水汽压 Es [Pa]
    a_water, b_water = 7.5, 237.3
    Es = 6.1078 * 10 ** (a_water * t_c / (b_water + t_c)) * 100  # 水面

    # Step 4: 计算相对于冰的过饱和度 Si [-]
    Si = Es / Ei - 1
    Si = np.where(Si == 0, np.nan, Si)  # 避免除以0

    # Step 5: 计算空气热导率 Ka [J/(m·s·K)]
    Ka = (4.39 + 0.071 * t_k) * 1e-3

    # Step 6: 计算冰晶形成时间 tau_gl [秒]
    term_a = rou_i / (4 * np.pi * c * Si)
    term_b = (9 * np.pi / 2) ** (1 / 3) * (1 / rou_i) ** (2 / 3)
    term_c = (Li ** 2) / (Ka * Rv * t_k ** 2) + (Rv * t_k) / (Ei * Dv)
    term_d = (LWC / ICNC) ** (2 / 3)

    print(term_a, term_b, term_c, term_d)

    tau_gl = term_a * term_b * term_c * term_d

    # 计算通风因子

    rho_air = p * 100/(R * t_k)
    dy_vis0 = 18.27 * 1e-3# dynamic viscosity at 291.15k
    dy_viscosity = dy_vis0 * (291.5 + 120) / (t_k + 120) * (t_k / 291.5) ** 1.5  # uPa s = 1.d-3 gm-1s-1
    kn_viscosity = dy_viscosity / rho_air  # unit:m2s

    rkan = (5.69 + 0.017 * (t_k - 273.15)) * 418.684 * 1e-5  # unit W/(m.K);! normal thermal conductivity
    diffusivity = rkan / (rho_air * cpd * 1e-3)  # unit m2/s ; thermal diffusivity

    NSC = kn_viscosity / diffusivity  #0.632
    rey_num = abs(veloc * Diam *0.5/kn_viscosity)
    XP = NSC ** 0.333 * rey_num ** 0.5
    if XP <= 1.0:
        fv = 1 + 0.14 * XP ** 2
    else:
        fv = 0.86 + 0.28 * XP

    print(fv)

    return tau_gl / fv

t = calculate_tau_gl(435,273.15-29,0.005,0.014,-1.5,96)
print(t)