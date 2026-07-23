import os
import pandas as pd
import matplotlib.pyplot as plt
import xarray as xr
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.interpolate import interp1d
from matplotlib.ticker import AutoMinorLocator
from pyproj import Geod
from scipy.optimize import curve_fit
from scipy.stats import gaussian_kde
from sklearn.neighbors import KernelDensity
from numpy.polynomial import Polynomial
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge, Lasso
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score

# 设置matplotlib支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'Microsoft YaHei']  # 添加备选字体
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号


# %% ===== 平滑函数 =====
def boxcar_smooth(data, window_size=5):
    data = np.ravel(data)
    if len(data) < window_size:
        return data
    # 使用 'same' 模式保持输出长度与输入相同
    smoothed = np.convolve(data, np.ones(window_size) / window_size, mode='same')
    # 处理边界效应
    half_window = window_size // 2
    smoothed[:half_window] = data[:half_window]
    smoothed[-half_window:] = data[-half_window:]
    return smoothed


# %% ===== 方向调整 =====
def reverse_data_if_needed(direction, data):
    """确保数据按 direction 反转，支持多维数组"""
    if direction == '1':
        if isinstance(data, np.ndarray):
            return np.copy(data[::-1])  # 显式创建副本并反转
        else:
            return data[::-1]  # 普通 Python 序列
    return data


# %% ===== IWC计算 =====
def calculate_iwc(psd_data, cell_sizes, missing_value=-32767.0):
    psd_data = np.array(psd_data, dtype=np.float64)
    psd_data = np.where(psd_data == missing_value, np.nan, psd_data)
    cell_sizes = np.array(cell_sizes, dtype=np.float64)
    D_cm = cell_sizes * 1e-4  # 转换为厘米
    rho_e = 0.0056 * (D_cm ** -1.1)  # 有效密度公式
    m_i = (np.pi / 6) * (D_cm ** 3) * rho_e  # 单个冰晶质量 (kg)
    iwc = np.nansum(psd_data * m_i * 1e3, axis=-1)  # 转换为 g/m³
    return iwc


# %% ===== 粒径计算 =====
def calculate_diameters(file_path, start_time, end_time):
    data = xr.open_dataset(file_path)
    time = data.sel(time=slice(start_time, end_time)).time.data
    psd_data = data.sel(time=slice(start_time, end_time))['C2DC_IBR'].values[:, 0, :]
    psd_data = np.where(psd_data < 0, 0, psd_data)  # 负值归零

    CellSizes = np.array([25.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0,
                          600.0, 800.0, 1000.0, 1250.0, 1500.0, 2000.0, 2500.0, 3000.0,
                          4000.0, 5000.0, 6000.0, 7000.0])

    Dn, Dm, Dmax = np.full(len(time), np.nan), np.full(len(time), np.nan), np.full(len(time), np.nan)
    for i in range(len(time)):
        psd = psd_data[i]
        valid = psd > 0
        if np.any(valid):
            total_psd = np.sum(psd[valid])
            if total_psd > 0:
                Dn[i] = np.sum(psd[valid] * CellSizes[valid]) / total_psd
                Dm[i] = np.sum(psd[valid] * CellSizes[valid] ** 4) / np.sum(psd[valid] * CellSizes[valid] ** 3)
            Dmax[i] = CellSizes[valid][-1] if np.any(valid) else np.nan
    # 时间转换为秒数（兼容性更好的方式）
    time_numeric = (time - time[0]).astype(np.int64) / 1e9  # 转换为秒
    return time_numeric, Dn, Dm, Dmax


# %% ===== 导数计算 =====
def calculate_derivative(data, time_data, smooth_window=5):
    time_data = np.asarray(time_data)
    data = np.asarray(data)
    dt = np.empty_like(data)

    # 使用中心差分法计算导数
    dt[1:-1] = (data[2:] - data[:-2]) / (time_data[2:] - time_data[:-2])
    dt[0] = (data[1] - data[0]) / (time_data[1] - time_data[0])
    dt[-1] = (data[-1] - data[-2]) / (time_data[-1] - time_data[-2])

    # 设定负导数为 NaN
    dt[dt < 0] = np.nan

    # 插值填补NaN
    if np.any(np.isnan(dt)):
        valid = ~np.isnan(dt)
        interpolator = interp1d(
            time_data[valid], dt[valid],
            kind='linear', fill_value='extrapolate'
        )
        dt = interpolator(time_data)

    # 统一平滑处理
    dt_smooth = uniform_filter1d(dt, size=smooth_window)
    return dt, dt_smooth  # 只返回两个值：原始导数和平滑后的导数


# %% ===== LWC去噪 & 插值 =====
def process_lwc(lwc_data):
    lwc_clean = np.array(lwc_data, dtype=np.float32)
    invalid_mask = (lwc_clean < 0) | np.isnan(lwc_clean)

    if np.any(~invalid_mask):
        valid_indices = np.where(~invalid_mask)[0]
        if len(valid_indices) >= 2:
            lwc_clean[invalid_mask] = np.interp(
                np.where(invalid_mask)[0], valid_indices, lwc_clean[valid_indices]
            )
        else:
            lwc_clean[invalid_mask] = 0
    else:
        lwc_clean[:] = 0
    return lwc_clean


# %% ===== 粒子生长时间计算 =====
def compute_growth_time(lons, lats, ux, vy):
    geod = Geod(ellps="WGS84")
    x = np.zeros(len(lons))
    y = np.zeros(len(lats))
    lon0, lat0 = lons[0], lats[0]

    for i in range(len(lons)):
        _, _, dx = geod.inv(lon0, lat0, lons[i], lat0)
        _, _, dy = geod.inv(lon0, lat0, lon0, lats[i])
        x[i] = dx if lons[i] >= lon0 else -dx
        y[i] = dy if lats[i] >= lat0 else -dy

    # 计算主导风向
    mean_u, mean_v = np.mean(ux), np.mean(vy)
    wind_speed = np.sqrt(mean_u ** 2 + mean_v ** 2)
    if wind_speed == 0:  # 避免除以零
        return np.zeros(len(lons))
    wind_dir = np.array([mean_u, mean_v]) / wind_speed

    # 投影距离计算
    dx = x - x[0]
    dy = y - y[0]
    projected_dist = dx * wind_dir[0] + dy * wind_dir[1]
    growth_time = projected_dist / wind_speed
    return growth_time


def theoretical_freezingtime(T_C, W, N_i, rho_i=917, c=1, L_i=2.834e6, k=0.023, R_v=461.5, D=1.897e-5):
    """
    计算冰晶生长时间常数 τ_gl。

    参数:
        T_K (float): 温度（单位：开尔文）
        W (float): 液态水含量（单位：kg/m³）
        N_i (float): 冰粒子浓度（单位：m^-3）
        rho_i (float): 冰的密度（默认917 kg/m³）
        c (float): 冰粒子形状因子（默认1，球形）
        L_i (float): 冰升华潜热（默认2.834e6 J/kg）
        k (float): 空气导热系数（默认0.023 W/(m·K)）
        R_v (float): 水汽比气体常数（默认461.5 J/(kg·K)）
        D (float): 水汽扩散系数（默认1.897e-5 m²/s）

    返回:
        float: τ_gl（单位：秒）
    """
    T_K = T_C + 273.15  # 转换为摄氏度
    W = W*10**(-3)
    N_i = N_i*10**(3)

    # 计算饱和水汽压（单位：Pa）
    # 使用修正的Magnus公式
    E_w = 611.21 * np.exp(17.67 * T_C / (T_C + 243.5))  # 过冷水
    E_i = 611.15 * np.exp(22.587 * T_C / (T_C + 273.15))  # 冰
    S_i = (E_w / E_i) - 1

    # 如果S_i为负，返回None而不是抛出错误
    if S_i <= 0:
        print(f"警告: 过饱和度S_i为负或零 (S_i = {S_i:.4f})")
        print(f"温度: {T_C:.2f}°C")
        print(f"饱和水汽压 E_w: {E_w:.2f} Pa")
        print(f"饱和冰汽压 E_i: {E_i:.2f} Pa")
        return None

    # 计算各项
    term1 = rho_i / (4 * np.pi * c * S_i)
    term2 = (9 * np.pi / 2) ** (1 / 3)
    term3 = (1 / rho_i) ** (2 / 3)
    term4 = (W / N_i) ** (2 / 3)

    # 括号内两项
    part1 = (L_i ** 2) / (k * R_v * T_K ** 2)
    part2 = (R_v * T_K) / (E_i * D)
    term5 = part1 + part2

    # 计算最终结果
    tau_gl = term1 * term2 * term3 * term4 * term5
    return tau_gl


# %% ===== 创建新的growth time绘图函数 =====
def plot_growth_time_analysis(growth_time, lmf, output_dir, file_path, start_time, direction):
    """绘制growth time和LMF的关系图，并标记出最接近y=1和y=exp(-1)的点"""
    # 创建DataFrame并排序
    df = pd.DataFrame({
        'growthtime': growth_time,
        'lmf': lmf
    }).sort_values('growthtime')
    # print(f"\n=== Growth Time Analysis Debug Info ===")
    # print(f"Data point count: {len(df)}")

    # 移除无效值
    valid_mask = (~np.isnan(df['lmf'])) & (df['lmf'] > 0)
    df = df[valid_mask].copy()
    # print(f"Valid data point count: {len(df)}")

    # 打印数据表格
    # print("\nGrowth Time and LMF Data Table:")
    print(df.to_string(index=False))

    if len(df) < 3:
        print("Warning: Not enough valid data points (less than 3)")
        return None

    try:
        # 找到最接近y=1的点
        y1_points = df[np.abs(df['lmf'] - 1.0) <= 0.15]
        if len(y1_points) == 0:
            print("Warning: No point found within 0.2 of y=1")
            return None
        y1_point = y1_points.iloc[0]  # 选择第一个满足条件的点

        # 找到最接近y=exp(-1)的点
        exp_minus_1 = np.exp(-1)
        y_exp_points = df[np.abs(df['lmf'] - exp_minus_1) <= 0.15]
        if len(y_exp_points) == 0:
            print("Warning: No point found within 0.2 of y=exp(-1)")
            return None
        y_exp_point = y_exp_points.iloc[0]  # 选择第一个满足条件的点

        # 创建图形
        fig, ax = plt.subplots(figsize=(10, 6))

        # 绘制完整的growth time和LMF数据（灰色实线）
        ax.plot(df['growthtime'], df['lmf'], 'gray', linewidth=1, label='Full Data')

        # 标记y=1和y=exp(-1)的点
        ax.scatter([y1_point['growthtime']], [y1_point['lmf']], 
                  color='red', s=100, marker='*', label='y=1')
        ax.scatter([y_exp_point['growthtime']], [y_exp_point['lmf']], 
                  color='blue', s=100, marker='*', label='y=exp(-1)')

        # 添加水平参考线
        ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
        ax.axhline(y=exp_minus_1, color='gray', linestyle='--', alpha=0.5)

        # 添加点信息
        point_text = (f"Points:\ny=1: ({y1_point['growthtime']:.2f}s, {y1_point['lmf']:.3f})\n"
                     f"y=exp(-1): ({y_exp_point['growthtime']:.2f}s, {y_exp_point['lmf']:.3f})")
        ax.text(0.02, 0.98, point_text,
                transform=ax.transAxes,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # 设置坐标轴标签和标题
        ax.set_xlabel('Growth Time (s)', fontsize=12)
        ax.set_ylabel('LMF', fontsize=12)
        ax.set_title('LMF vs Growth Time with Actual Points', fontsize=14)
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

        # 调整坐标轴范围
        x_min, x_max = ax.get_xlim()
        y_min, y_max = ax.get_ylim()
        ax.set_xlim(x_min - 0.05 * (x_max - x_min), x_max + 0.05 * (x_max - x_min))
        ax.set_ylim(y_min - 0.05 * (y_max - y_min), y_max + 0.05 * (y_max - y_min))

        # 创建新的输出目录
        new_output_dir = os.path.join(output_dir, "growth_time_analysis")
        os.makedirs(new_output_dir, exist_ok=True)

        # 保存图像
        plt.tight_layout()
        time_str = pd.to_datetime(start_time).strftime('%Y-%m-%d_%H-%M-%S')
        save_name = f"{os.path.basename(file_path).split('.')[0]}_{time_str}_{direction}_actual_points.png"
        save_path = os.path.join(new_output_dir, save_name)

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        # print(f"已保存Actual Points分析图: {save_path}")

        # 计算freezing time
        freezing_time = y_exp_point['growthtime'] - y1_point['growthtime']
        return freezing_time

    except Exception as e:
        # print(f"Error in Growth Time analysis: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


# %% ===== 创建新的时间序列图绘制函数 =====
def plot_time_series(time_subset, data_dict, growth_time, iwc, lwc, Dn, Dm, Dmax, lwc_deriv, lwc_deriv_smooth, iwc_deriv, iwc_deriv_smooth, lmf, output_dir, file_name, start_time, direction):
    """绘制时间序列图
    
    Args:
        time_subset: 时间数据
        data_dict: 包含所有变量的字典
        growth_time: 生长时间数据
        iwc: IWC数据
        lwc: LWC数据
        Dn, Dm, Dmax: 粒径数据
        lwc_deriv, lwc_deriv_smooth: LWC导数数据
        iwc_deriv, iwc_deriv_smooth: IWC导数数据
        lmf: LMF数据
        output_dir: 输出目录路径
        file_name: 文件名
        start_time: 开始时间
        direction: 方向
    """
    # 创建图形
    fig = plt.figure(figsize=(14, 21))
    axes = [plt.subplot(6, 1, i + 1) for i in range(6)]

    # 图1: 垂直速度和温度
    ax = axes[0]
    hw_start = data_dict['hw'][0]  # 获取绘图中的hw起始值
    ax.plot(time_subset, data_dict['hw'], 'b-', label='Vertical Velocity (m/s)')
    ax.set_ylabel('Vertical Velocity (m/s)', color='b')
    ax.tick_params(axis='y', labelcolor='b')
    ax_r = ax.twinx()
    ax_r.plot(time_subset, data_dict['trf'], 'r-', label='Temperature (°C)')
    ax_r.set_ylabel('Temperature (°C)', color='r')
    ax_r.tick_params(axis='y', labelcolor='r')
    ax.set_title('Vertical Velocity & Temperature')
    ax.legend(loc='upper left')
    ax_r.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    ax_r.grid(True, alpha=0.3)

    # 图2: IWC, LWC & ICNC
    ax = axes[1]
    # IWC
    ax.plot(growth_time, iwc, 'b--', alpha=0.5, label='IWC (Raw)')
    iwc_smooth = boxcar_smooth(iwc, window_size=5)
    ax.plot(growth_time, iwc_smooth, 'b-', label='IWC (Smoothed)')
    ax.set_ylabel('IWC (g/m³)', color='b')
    ax.tick_params(axis='y', labelcolor='b')
    
    # LWC
    ax_r = ax.twinx()
    ax_r.plot(growth_time, lwc, 'g--', alpha=0.5, label='LWC (Raw)')
    lwc_smooth = boxcar_smooth(lwc, window_size=5)
    ax_r.plot(growth_time, lwc_smooth, 'g-', label='LWC (Smoothed)')
    ax_r.set_ylabel('LWC (g/m³)', color='g')
    ax_r.tick_params(axis='y', labelcolor='g')
    
    # ICNC
    ax_r2 = ax.twinx()
    ax_r2.spines['right'].set_position(('outward', 60))
    icnc = data_dict['concic']
    ax_r2.plot(growth_time, icnc, 'r--', alpha=0.5, label='ICNC (Raw)')
    icnc_smooth = boxcar_smooth(icnc, window_size=5)
    ax_r2.plot(growth_time, icnc_smooth, 'r-', label='ICNC (Smoothed)')
    ax_r2.set_ylabel('ICNC (/L)', color='r')
    ax_r2.tick_params(axis='y', labelcolor='r')
    
    ax.set_title('IWC, LWC & ICNC')
    ax.legend(loc='upper left')
    ax_r.legend(loc='upper center')
    ax_r2.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    ax_r.grid(True, alpha=0.3)
    ax_r2.grid(True, alpha=0.3)

    # 图3: 粒径参数
    ax = axes[2]
    ax.plot(growth_time, Dn, 'b--', label='Dn (Raw)')
    ax.plot(growth_time, Dm, 'g--', label='Dm (Raw)')
    ax.plot(growth_time, Dmax, 'r--', label='Dmax (Raw)')
    Dn_smooth = boxcar_smooth(Dn, window_size=5)
    Dm_smooth = boxcar_smooth(Dm, window_size=5)
    Dmax_smooth = boxcar_smooth(Dmax, window_size=5)
    ax.plot(growth_time, Dn_smooth, 'b-', label='Dn (Smoothed)')
    ax.plot(growth_time, Dm_smooth, 'g-', label='Dm (Smoothed)')
    ax.plot(growth_time, Dmax_smooth, 'r-', label='Dmax (Smoothed)')
    ax.set_ylabel('Diameter (μm)')
    ax.legend()
    ax.set_title('Particle Diameters')
    ax.grid(True, alpha=0.3)

    # 图4: LWC导数分析
    ax = axes[3]
    ax.plot(growth_time, lwc_deriv, 'b--', alpha=0.5, label='dLWC/dt (Raw)')
    ax.plot(growth_time, lwc_deriv_smooth, 'b-', label='dLWC/dt (Smoothed)')
    ax.set_yscale('log')
    ax.axhline(0, color='k', ls='--', alpha=0.5)
    ax.set_ylabel('Rate (g/m³/s)')
    ax.legend()
    ax.set_title('LWC Rate')
    ax.grid(True, alpha=0.3)

    # 图5: IWC导数分析
    ax = axes[4]
    ax.plot(growth_time, iwc_deriv, 'r--', alpha=0.5, label='dIWC/dt (Raw)')
    ax.plot(growth_time, iwc_deriv_smooth, 'r-', label='dIWC/dt (Smoothed)')
    ax.set_yscale('log')
    ax.axhline(0, color='g', ls='--', alpha=0.5)
    ax.set_ylabel('Rate (g/m³/s)')
    ax.legend()
    ax.set_title('IWC Rate')
    ax.grid(True, alpha=0.3)

    # 图6: LMF分析
    ax = axes[5]
    ax.plot(growth_time, lmf, 'b-', label='LMF')
    ax.scatter(growth_time, lmf, c='r', s=10, alpha=0.5)
    ax.set_ylabel('LMF')
    ax.set_xlabel('Growth Time (s)')
    ax.legend()
    ax.set_title('LMF vs Growth Time')
    ax.grid(True, alpha=0.3)

    # 保存图像
    plt.tight_layout()
    time_str = pd.to_datetime(start_time).strftime('%Y-%m-%d_%H-%M-%S')
    save_name = f"{os.path.basename(file_name).split('.')[0]}_{time_str}_{direction}_time_series.png"
    save_path = os.path.join(output_dir, "time_series", save_name)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"已保存时间序列图: {save_path}")

    # 返回hw起始值
    return hw_start


# %% ===== 主处理函数 =====
def process_file(file_path, start_time, end_time, output_dir, direction):
    # 数据读取与预处理
    ds = xr.open_dataset(file_path)
    time_data = pd.to_datetime(ds['time'].values)
    mask = (time_data >= start_time) & (time_data <= end_time)
    time_subset = time_data[mask]

    # 提取变量
    variables = ['C2DC_IBR', 'lwc100', 'hw', 'trf', 'LONC', 'LATC', 'ux', 'vy', 'concic', 'PALT']
    data_dict = {var: ds[var].values[mask] for var in variables}
    data_dict['lwc100'] = data_dict['lwc100'].flatten()
    data_dict['concic'] = data_dict['concic'].flatten()  # 确保concic是一维数组

    # 方向调整
    for var in ['C2DC_IBR', 'lwc100', 'hw', 'trf', 'concic']:
        data_dict[var] = reverse_data_if_needed(direction, data_dict[var])

    # 计算关键参数
    CellSizes = np.array([25.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0,
                          600.0, 800.0, 1000.0, 1250.0, 1500.0, 2000.0, 2500.0, 3000.0,
                          4000.0, 5000.0, 6000.0, 7000.0])

    # IWC计算
    iwc = calculate_iwc(data_dict['C2DC_IBR'], CellSizes).flatten()

    # LWC处理
    lwc = process_lwc(data_dict['lwc100'])

    # 粒径参数
    time_num, Dn, Dm, Dmax = calculate_diameters(file_path, start_time, end_time)

    # ICNC计算（使用concic）
    icnc_data = data_dict['concic']

    # LMF计算
    total_water = lwc + iwc
    lmf = np.divide(lwc, total_water, out=np.zeros_like(lwc), where=total_water != 0)

    # 计算growth time
    growth_time = compute_growth_time(
        data_dict['LONC'].flatten(),
        data_dict['LATC'].flatten(),
        data_dict['ux'].flatten(),
        data_dict['vy'].flatten()
    )

    # 计算平均温度
    mean_temp = np.mean(data_dict['trf'])
    
    # 计算平均垂直风速
    mean_hw = np.mean(data_dict['hw'])

    # 计算freezing time（不绘制图片）
    df = pd.DataFrame({
        'growthtime': growth_time,
        'lmf': lmf
    }).sort_values('growthtime')
    
    valid_mask = (~np.isnan(df['lmf'])) & (df['lmf'] > 0)
    df = df[valid_mask].copy()
    
    if len(df) >= 2:
        y1_points = df[np.abs(df['lmf'] - 1.0) <= 0.15]
        y_exp_points = df[np.abs(df['lmf'] - np.exp(-1)) <= 0.15]
        
        if len(y1_points) > 0 and len(y_exp_points) > 0:
            y1_point = y1_points.iloc[0]
            y_exp_point = y_exp_points.iloc[0]
            freezing_time = y_exp_point['growthtime'] - y1_point['growthtime']
        else:
            freezing_time = None
    else:
        freezing_time = None

    # 计算max_lwc和max_icnc
    max_lwc = np.max(lwc)
    max_icnc = np.max(icnc_data)

    # 计算导数
    lwc_deriv, lwc_deriv_smooth = calculate_derivative(lwc, growth_time)
    iwc_deriv, iwc_deriv_smooth = calculate_derivative(iwc, growth_time)

    # 获取hw起始值
    hw_start = data_dict['hw'][0]

    # 计算理论冻结时间
    theoretical_ft = theoretical_freezingtime(mean_temp, max_lwc, max_icnc)

    return freezing_time, max_lwc, max_icnc, mean_temp, mean_hw, hw_start, theoretical_ft


# %% ===== 创建新的散点图绘制函数 =====
def plot_scatter_analysis(results, output_dir):
    """绘制散点分析图
    
    Args:
        results: 包含(freezing_time, max_lwc, max_icnc, mean_temp, mean_hw, hw_start, theoretical_ft)的列表
        output_dir: 输出目录路径
    """
    if not results:
        print("No valid results to plot")
        return

    # 1. 数据准备
    # 提取数据并计算比值
    freezing_times = [r[0] for r in results]
    max_lwcs = [r[1] for r in results]  # LWC单位为g/m³
    max_icncs = [r[2] for r in results]
    mean_temps = [r[3] for r in results]  # 平均温度
    theoretical_fts = [r[6] for r in results]  # 理论冻结时间
    lwc_icnc_ratios = [np.log10(lwc/icnc) for lwc, icnc in zip(max_lwcs, max_icncs)]

    # 2. 创建图形
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # 3. 绘制第一个子图：maxLWC vs maxICNC
    # 3.1 绘制散点图，使用温度作为颜色
    scatter = ax1.scatter(max_lwcs, max_icncs, c=mean_temps, 
                         cmap='coolwarm', s=100, alpha=0.7)
    cbar = plt.colorbar(scatter, ax=ax1)
    cbar.set_label('Temperature (°C)')
    
    # 3.2 设置第一个子图的标签和样式
    ax1.set_xlabel('Max LWC (g/m3)', fontsize=12)
    ax1.set_ylabel('Max ICNC (/L)', fontsize=12)
    ax1.set_title('Max LWC vs Max ICNC', fontsize=14)
    ax1.grid(True, alpha=0.3)

    # 4. 绘制第二个子图：log10(LWC/ICNC) vs Temperature
    # 4.1 绘制散点图，使用冻结时间作为颜色
    scatter2 = ax2.scatter(lwc_icnc_ratios, mean_temps, c=freezing_times, 
                          cmap='viridis', s=100, alpha=0.7)
    cbar2 = plt.colorbar(scatter2, ax=ax2)
    cbar2.set_label('Freezing Time (s)')
    
    # 4.2 添加理论冻结时间的等值线
    # 创建网格点
    x_grid = np.linspace(min(lwc_icnc_ratios), max(lwc_icnc_ratios), 100)
    y_grid = np.linspace(min(mean_temps), max(mean_temps), 100)
    X, Y = np.meshgrid(x_grid, y_grid)
    
    # 计算理论冻结时间的等值线
    Z = np.zeros_like(X)
    for i in range(len(x_grid)):
        for j in range(len(y_grid)):
            # 使用实际数据中的LWC和ICNC值
            ratio = 10 ** x_grid[i]  # 还原LWC/ICNC比值
            lwc = np.mean(max_lwcs)  # 使用平均LWC值
            icnc = lwc / ratio  # 根据比值计算ICNC
            
            # 计算理论冻结时间
            ft = theoretical_freezingtime(Y[j,i], lwc, icnc)
            Z[j,i] = ft if ft is not None else 0
    
    # 绘制等值线
    CS = ax2.contour(X, Y, Z, levels=10, colors='k', alpha=0.5)
    ax2.clabel(CS, inline=True, fontsize=8)
    
    # 4.3 设置第二个子图的标签和样式
    ax2.set_xlabel('log10(LWC/ICNC) (g/m$^3$L)', fontsize=12)
    ax2.set_ylabel('Temperature (°C)', fontsize=12)
    ax2.set_title('Temperature vs log10(LWC/ICNC)', fontsize=14)
    ax2.grid(True, alpha=0.3)

    # 5. 保存图像
    plt.tight_layout()
    save_path = os.path.join(output_dir, "scatter_analysis", "scatter_analysis_temp.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"已保存散点分析图: {save_path}")


# %% ===== 创建新的数据表格打印函数 =====
def print_data_table(results, file_names, start_times, first_hw_values):
    """打印数据表格，包含平均温度、hw、freezing time、log(LWC/ICNC)和文件名
    
    Args:
        results: 包含(freezing_time, max_lwc, max_icnc, mean_temp, mean_hw, hw_start, theoretical_ft)的列表
        file_names: 对应的文件名列表
        start_times: 对应的开始时间列表
        first_hw_values: 每组hw的起始时间点值
    """
    # 创建DataFrame
    data = []
    for (freezing_time, max_lwc, max_icnc, mean_temp, mean_hw, hw_start, theoretical_ft), file_name, start_time, first_hw in zip(results, file_names, start_times, first_hw_values):
        lwc_icnc_ratio = np.log10(max_lwc/max_icnc) if max_icnc > 0 else np.nan
        # 格式化开始时间
        start_time_str = pd.to_datetime(start_time).strftime('%Y-%m-%d %H:%M:%S')
        data.append({
            'File Name & Start Time': f"{os.path.basename(file_name)} ({start_time_str})",
            'First HW (m/s)': f"{first_hw:.2f}",
            'Mean Temperature (°C)': f"{mean_temp:.2f}",
            'Mean Vertical Wind (m/s)': f"{mean_hw:.2f}",
            'Freezing Time (s)': f"{freezing_time:.2f}",
            'Theoretical Freezing Time (s)': "N/A" if theoretical_ft is None else f"{theoretical_ft:.2f}",
            'log10(LWC/ICNC)': f"{lwc_icnc_ratio:.2f}",
            'Max LWC (g/m3)': f"{max_lwc:.2f}",
            'Max ICNC (/L)': f"{max_icnc:.2f}"
        })
    
    # 创建DataFrame并打印
    df = pd.DataFrame(data)
    print("\n=== Data Summary Table ===")
    print(df.to_string(index=False))
    print("\n")


# %% ===== 主程序 =====
if __name__ == "__main__":
    excel_path = "E:/wave/coding/revise - sort_distance.xlsx"
    output_dir = "E:/wave/pictures/418output"  # 修改为当前目录下的418output文件夹
    os.makedirs(output_dir, exist_ok=True)  # 确保输出目录存在

    print("开始读取Excel文件...")
    try:
        df = pd.read_excel(excel_path)
        print(f"成功读取Excel文件，共{len(df)}行数据")
    except Exception as e:
        print(f"读取Excel文件失败: {str(e)}")
        exit(1)

    results = []
    skipped_files = []
    processed_files = []
    processed_start_times = []
    first_hw_values = []  # 存储每组hw的起始时间点值
    
    print("\n开始处理数据文件...")
    for idx, row in df.iterrows():
        file = row['file path']
        start = pd.to_datetime(row['start time'])
        end = pd.to_datetime(row['end time'])
        direction = str(row['direction'])
        
        print(f"\n处理第{idx+1}个文件: {file}")
        print(f"时间范围: {start} 到 {end}")
        print(f"方向: {direction}")

        try:
            # 处理文件并获取结果
            freezing_time, max_lwc, max_icnc, mean_temp, mean_hw, hw_start, theoretical_ft = process_file(file, start, end, output_dir, direction)
            if freezing_time is not None:
                print(f"成功处理文件，冻结时间: {freezing_time:.2f}s")
                results.append((freezing_time, max_lwc, max_icnc, mean_temp, mean_hw, hw_start, theoretical_ft))
                processed_files.append(file)
                processed_start_times.append(start)
                first_hw_values.append(hw_start)
            else:
                print("警告: 未找到有效的冻结时间")
                skipped_files.append((file, "No valid result returned"))
        except Exception as e:
            print(f"处理文件时出错: {str(e)}")
            skipped_files.append((file, str(e)))
    
    print("\n处理完成，统计信息:")
    print(f"成功处理文件数: {len(results)}")
    print(f"跳过文件数: {len(skipped_files)}")
    
    # 打印数据表格
    if results:
        print("\n开始打印数据表格...")
        print_data_table(results, processed_files, processed_start_times, first_hw_values)
        print("\n开始生成散点图...")
        plot_scatter_analysis(results, output_dir)
        print("分析完成！")
    else:
        print("没有有效的结果可以显示")