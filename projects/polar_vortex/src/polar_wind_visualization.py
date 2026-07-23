#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
极地帽地区风速移动可视化脚本
根据每日极大风速统计结果，生成极地投影下的风速移动轨迹图
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from datetime import datetime, timedelta
from scipy.ndimage import zoom, gaussian_filter  # 添加高斯模糊函数导入
from scipy.interpolate import griddata, Rbf
from scipy.ndimage import binary_erosion, distance_transform_edt
from shapely.geometry import Point
import geopandas as gpd

# 确保中文显示正常
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置matplotlib支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号

def load_wind_data(csv_file_path):
    """
    加载风速统计数据
    
    Args:
        csv_file_path: CSV文件路径
    
    Returns:
        DataFrame: 加载并处理后的风速数据
    """
    try:
        print(f"[数据加载] 正在加载文件: {csv_file_path}")
        
        # 读取CSV文件
        df = pd.read_csv(csv_file_path)
        
        # 打印数据结构以调试
        print(f"[数据加载] 数据列名: {list(df.columns)}")
        print(f"[数据加载] 数据行数: {len(df)}")
        if len(df) > 0:
            print(f"[数据加载] 前5行数据:\n{df.head()}")
        
        # 转换日期格式
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
        
        # 检查并转换经纬度
        # 支持两种数据格式：直接的经纬度列和max_speed_前缀列
        if 'longitude' not in df.columns:
            if 'max_speed_longitude' in df.columns:
                print("[数据加载] 使用max_speed_longitude列")
                df['longitude'] = df['max_speed_longitude'].apply(lambda x: x if x <= 180 else x - 360)
            else:
                print("[警告] 数据中缺少经度列")
        else:
            # 如果已有longitude列，确保范围正确
            df['longitude'] = df['longitude'].apply(lambda x: x - 360 if x > 180 else x)
        
        if 'latitude' not in df.columns:
            if 'max_speed_latitude' in df.columns:
                print("[数据加载] 使用max_speed_latitude列")
                df['latitude'] = df['max_speed_latitude']
            else:
                print("[警告] 数据中缺少纬度列")
        
        # 确保风速列名称正确
        if 'max_speed' in df.columns and 'max_wind_speed' not in df.columns:
            print("[数据加载] 将'max_speed'列重命名为'max_wind_speed'")
            df = df.rename(columns={'max_speed': 'max_wind_speed'})
        
        # 中国地区的数据范围（经度73°33′E至135°05′E，纬度3°51′N至53°33′N）
        # 转换为十进制：经度约73.55°E至135.0833°E，纬度约3.85°N至53.55°N
        china_data = df[(df['longitude'] >= 73.55) & (df['longitude'] <= 135.0833) & 
                        (df['latitude'] >= 3.85) & (df['latitude'] <= 53.55)].copy()
        
        print(f"[数据加载] 原始数据总行数: {len(df)}")
        print(f"[数据加载] 中国地区数据行数: {len(china_data)}")
        if len(china_data) > 0:
            print(f"[数据加载] 日期范围: {china_data['date'].min().strftime('%Y-%m-%d')} 到 {china_data['date'].max().strftime('%Y-%m-%d')}")
        
        return china_data
    except Exception as e:
        print(f"[错误] 加载数据时出错: {e}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame()

def create_china_wind_visualization(china_data, output_dir):
    """
    创建中国地区风速移动的可视化
    
    Args:
        china_data: 中国地区的风速数据
        output_dir: 输出目录
    """
    print(f"[DEBUG] 进入create_china_wind_visualization函数")
    print(f"[DEBUG] 输出目录: {output_dir}")
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    print(f"[DEBUG] 输出目录已确保存在")
    
    # 按日期排序
    sorted_data = china_data.sort_values('date')
    print(f"[DEBUG] 数据已排序，共{len(sorted_data)}行")
    
    # 创建中国地区风速移动图
    print(f"[DEBUG] 准备调用create_single_china_plot")
    create_single_china_plot(sorted_data, '中国', output_dir)
    print(f"[DEBUG] create_single_china_plot调用完成")
    
    # 如果数据足够，创建动画
    if len(sorted_data) >= 10:
        # 不再调用create_china_wind_animation函数，不再生成中国地区风速分布动画
        pass

def create_single_china_plot(data, region_name, output_dir):
    """
    创建中国地区风速填色图，确保颜色只在中国境内显示，完全贴合中国国界
    
    Args:
        data: 中国地区的风速数据
        region_name: 地区名称
        output_dir: 输出目录
    """
    print(f"[中国边界处理] 进入create_single_china_plot函数，地区: {region_name}")
    print(f"[中国边界处理] 数据形状: {data.shape}")
    # 设置PlateCarree投影，适合中国地区
    projection = ccrs.PlateCarree()
    
    # 创建图形和轴对象，确保fig变量已定义
    fig, ax = plt.subplots(figsize=(12, 8), subplot_kw={'projection': projection})
    
    # 设置中国地区地图范围（包含全部中国领土）
    ax.set_extent([70, 140, 18, 55], crs=ccrs.PlateCarree())
    
    # 添加经纬度网格
    print(f"[地图增强] 添加经纬度网格")
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                     linewidth=0.5, color='gray', linestyle='--', alpha=0.5)
    gl.top_labels = False  # 关闭顶部标签
    gl.right_labels = False  # 关闭右侧标签
    gl.xlabel_style = {'size': 10}
    gl.ylabel_style = {'size': 10}
    
    # 添加主要城市标记
    print(f"[地图增强] 添加主要城市标记并使用PathEffects添加白色描边")
    # 导入PathEffects库用于添加文字描边
    from matplotlib.patheffects import withStroke
    
    cities = {
        '北京': (116.4074, 39.9042),
        '上海': (121.4737, 31.2304),
        '广州': (113.2644, 23.1291),
        '深圳': (114.0579, 22.5431),
        '成都': (104.0665, 30.5728),
        '杭州': (120.1551, 30.2741),
        '武汉': (114.3055, 30.5928),
        '西安': (108.9480, 34.3416),
        '南京': (118.7674, 32.0603),
        '重庆': (106.5501, 29.4316),
        '哈尔滨': (126.6328, 45.8038),
        '乌鲁木齐': (87.6168, 43.7934),
        '拉萨': (91.1328, 29.6500),
        '呼和浩特': (111.7519, 40.8414),
        '昆明': (102.7122, 25.0406)
    }
    
    # 定义白色描边效果
    stroke_effect = withStroke(linewidth=3, foreground='white')
    
    # 绘制城市点和标签
    for city, (lon, lat) in cities.items():
        ax.plot(lon, lat, 'ro', markersize=4, transform=ccrs.PlateCarree())
        ax.text(lon + 0.5, lat + 0.5, city, fontsize=9,
                transform=ccrs.PlateCarree(), color='black',
                path_effects=[stroke_effect])  # 添加白色描边效果
    
    # 创建颜色映射 - 调整为更明亮的色调，使用viridis的全部范围
    # 导入LinearSegmentedColormap以创建自定义颜色映射
    from matplotlib.colors import LinearSegmentedColormap
    
    # 使用viridis色带的全部范围，这本身就是一个非常明亮和清晰的颜色映射
    viridis = plt.cm.viridis
    
    # 获取viridis的全部颜色范围，使图像更加明亮生动
    # 从深蓝色渐变到亮黄色，提供更广泛的明亮色调
    new_colors = viridis(np.linspace(0, 1.0, 256))
    
    # 可以选择性地增加颜色亮度，使图像更加鲜明
    # 这里不调整RGB值，因为viridis已经设计得很好看且明亮
    
    # 创建新的颜色映射
    bright_cmap = LinearSegmentedColormap.from_list('bright_viridis', new_colors)
    
    # 计算实际数据的范围，使用更精确的区间
    min_speed = data['max_wind_speed'].min()
    max_speed = data['max_wind_speed'].max()
    print(f"[颜色映射优化] 数据实际范围: {min_speed:.1f} - {max_speed:.1f} m/s")
    
    # 使用数据的实际范围，稍微扩展以包含所有值
    norm = Normalize(vmin=min_speed - 1, vmax=max_speed + 1)
    cmap = blue_green_cmap
    
    # 为了创建填色图，我们需要对数据进行插值处理
    from scipy.interpolate import griddata
    
    # 创建网格
    xi = np.linspace(70, 140, 500)
    yi = np.linspace(18, 55, 500)
    xi, yi = np.meshgrid(xi, yi)
    
    # 使用griddata进行插值
    try:
        print(f"[中国边界处理] 开始插值处理")
        # 增加griddata的填充值参数，提高插值质量
        # 尝试使用数据的最小值作为填充值，以避免NaN区域过大
        min_wind_speed = data['max_wind_speed'].min() * 0.9  # 使用稍低于最小值的值
        zi = griddata((data['longitude'], data['latitude']), 
                     data['max_wind_speed'], 
                     (xi, yi), 
                     method='cubic',
                     fill_value=min_wind_speed)  # 使用最小值的90%作为填充值
        
        # 对于NaN区域，使用最近邻插值作为补充
        nan_mask = np.isnan(zi)
        if np.any(nan_mask):
            print(f"[中国边界处理] 为NaN区域应用最近邻插值补充")
            zi_nn = griddata((data['longitude'], data['latitude']), 
                            data['max_wind_speed'], 
                            (xi[nan_mask], yi[nan_mask]), 
                            method='nearest')
            zi[nan_mask] = zi_nn
        print(f"[中国边界处理] 插值完成，结果形状: {zi.shape}")
        
        # 创建精确的中国边界掩码
        print(f"[中国边界处理] 开始创建精确中国边界掩码")
        from shapely.geometry import Point
        from cartopy.io import shapereader
        
        # 加载国家边界数据
        print(f"[中国边界处理] 加载国家边界数据")
        shpfilename = shapereader.natural_earth(resolution='10m', category='cultural', name='admin_0_countries')
        reader = shapereader.Reader(shpfilename)
        countries = reader.records()
        
        # 查找中国边界（包含所有中国领土，包括港澳台）
        china_geometries = []
        print(f"[中国边界处理] 开始查找所有中国领土边界")
        for country in countries:
            country_name = country.attributes.get('NAME', '')
            country_name_cn = country.attributes.get('NAME_ZH', '')
            print(f"[中国边界处理] 检查国家: {country_name} / {country_name_cn}")
            # 查找所有中国相关区域
            if (country_name in ['China', 'Taiwan'] or 
                country_name_cn in ['中国', '中华人民共和国', '台湾']):
                china_geometries.append(country.geometry)
                print(f"[中国边界处理] 找到中国领土部分: {country_name} / {country_name_cn}")
        
        # 如果找到中国边界，创建精确的中国区域掩码
        if china_geometries:
            print(f"[中国边界处理] 使用精确中国边界创建掩码")
            
            # 创建高分辨率的掩码用于精确边界检查
            # 进一步提高精度，使用6倍降采样，提高边界精度
            low_res_factor = 6  # 进一步减少降采样比例，提高边界精度
            low_res_xi = xi[::low_res_factor, ::low_res_factor]
            low_res_yi = yi[::low_res_factor, ::low_res_factor]
            low_res_mask = np.zeros(low_res_xi.shape, dtype=bool)
            
            print(f"[中国边界处理] 创建中等分辨率掩码 ({low_res_xi.shape[0]}x{low_res_xi.shape[1]})")
            for i in range(low_res_xi.shape[0]):
                for j in range(low_res_xi.shape[1]):
                    point = Point(low_res_xi[i, j], low_res_yi[i, j])
                    # 检查点是否在中国任何一个区域内
                    for china_geom in china_geometries:
                        if china_geom.contains(point):
                            low_res_mask[i, j] = True
                            break
            
            print(f"[中国边界处理] 开始扩展低分辨率掩码")
            # 使用三次插值扩展掩码，获取更平滑的边界
            china_mask_float = zoom(low_res_mask.astype(float), low_res_factor, order=3)
            
            # 裁剪到合适大小
            if china_mask_float.shape != xi.shape:
                china_mask_float = china_mask_float[:xi.shape[0], :xi.shape[1]]
            
            # 应用高斯模糊平滑边界，但保持边界形状
            print(f"[中国边界处理] 应用高斯模糊(sigma=1.0)使边界更平滑但保持形状和细节")
            china_mask_float = gaussian_filter(china_mask_float, sigma=1.0)  # 进一步降低sigma值以保持更高精度的边界
            
            # 转换为二值掩码，使用较低的阈值以更好地覆盖边界内侧
            # 降低阈值以确保填色区完全覆盖国界内部，消除白色缝隙
            mask = (china_mask_float > 0.4)
            print(f"[中国边界处理] 精确中国边界掩码创建完成")
        else:
            print(f"[中国边界处理] 警告：未找到中国边界数据，使用矩形区域")
            # 仅作为备选方案
            mask = (xi >= 73) & (xi <= 135) & (yi >= 18) & (yi <= 53)
        
        # 应用掩码处理，简化边界过渡逻辑以确保填色完全覆盖国界内部
        print(f"[中国边界处理] 应用掩码确保填色完全覆盖国界内部")
        
        # 保留原始插值数据作为基础
        zi_base = zi.copy()
        
        # 应用适度的高斯模糊，保持数据准确性和边界清晰度
        zi_smoothed = gaussian_filter(zi_base, sigma=1.0)  # 进一步降低sigma值以保持风速细节和边界清晰度
        
        # 对非中国区域设置为NaN
        zi_smoothed[~mask] = np.nan
        
        # 转换为masked array用于绘图
        zi_smoothed = np.ma.masked_where(~mask, zi_smoothed)
        print(f"[中国边界处理] 边界平滑处理完成")
        
        # 统计信息
        print(f"[中国边界处理] 掩码形状: {mask.shape}, zi形状: {zi.shape}")
        print(f"[中国边界处理] 掩码后有效数据比例: {(~zi_smoothed.mask).mean():.3f}")
        
        # 创建填色图，只在中国境内显示
        print(f"[中国边界处理] 创建填色图，严格限制在中国国界内")
        # 增加填色级别数，添加antialiased=True参数，修复白色空隙问题，调整alpha值以增强边界可见性
        # 使用zorder确保填色在边界线下方
        contourf = ax.contourf(xi, yi, zi_smoothed, 120, 
                             cmap=cmap, norm=norm, 
                             transform=ccrs.PlateCarree(), 
                             alpha=1.0,  # 使用完全不透明，消除边界模糊导致的白色
                             antialiased=True,  # 启用抗锯齿，修复等值线间的白色空隙
                             zorder=1)  # 确保填色在底层
        
        # 添加等高线，只在中国境内显示
        print(f"[中国边界处理] 添加等高线")
        # 使用平滑后的数据创建等高线，调整为浅灰色、细线宽
        contour = ax.contour(xi, yi, zi_smoothed, 8, 
                           colors='#e0e0e0',  # 浅灰色
                           linewidths=0.5,     # 细线宽
                           transform=ccrs.PlateCarree())
        
        # 添加等高线标签
        print(f"[中国边界处理] 添加等高线标签")
        ax.clabel(contour, inline=True, fontsize=10, fmt='%.1f')  # 增大标签字体
        
        # 添加清晰的中国边界线
        print(f"[中国边界处理] 添加清晰的中国边界线")
        # 重新绘制中国边界，使用稍粗的黑色线条
        ax.add_feature(cfeature.NaturalEarthFeature(category='cultural',
                                                  name='admin_0_countries',
                                                  scale='10m',
                                                  facecolor='none',
                                                  edgecolor='black',
                                                  linewidth=1.5),
                      zorder=10)
        
        # 添加省界（灰色）
        print(f"[中国边界处理] 添加省界（灰色）")
        # 尝试加载并添加省级边界
        try:
            # 对于中国省界，使用admin_1_states_provinces
            ax.add_feature(cfeature.NaturalEarthFeature(category='cultural',
                                                      name='admin_1_states_provinces',
                                                      scale='10m',
                                                      facecolor='none',
                                                      edgecolor='gray',
                                                      linewidth=0.8),
                          zorder=9)
        except Exception as e:
            print(f"[中国边界处理] 加载省界数据失败: {str(e)}")
        
        # 已删除南海小图
        
    except Exception as e:
        print(f"[DEBUG] 插值或掩码处理失败: {str(e)}")
        import traceback
        traceback.print_exc()
        # 如果处理失败，使用散点图作为备选
        # 只在中国境内显示散点
        print(f"[DEBUG] 使用散点图备选方案")
        from shapely.geometry import Point
        
        # 筛选出中国境内的数据点
        china_points = []
        wind_speeds = []
        
        # 简单的中国边界矩形筛选（作为备选方案）
        print(f"[DEBUG] 使用矩形边界筛选中国境内数据点")
        for idx, row in data.iterrows():
            # 使用简化的矩形边界作为备选
            if 73 <= row['longitude'] <= 135 and 18 <= row['latitude'] <= 53:
                china_points.append((row['longitude'], row['latitude']))
                wind_speeds.append(row['max_wind_speed'])
        
        print(f"[DEBUG] 筛选后的数据点数量: {len(china_points)}")
        if china_points:
            china_lons, china_lats = zip(*china_points)
            sc = ax.scatter(china_lons, china_lats, 
                           c=wind_speeds, cmap=cmap, norm=norm, 
                           s=100, alpha=0.7, transform=ccrs.PlateCarree(),
                           edgecolors='black', linewidths=1)
        else:
            # 如果没有符合条件的点，显示所有数据
            print(f"[DEBUG] 显示所有数据点")
            sc = ax.scatter(data['longitude'], data['latitude'], 
                           c=data['max_wind_speed'], cmap=cmap, norm=norm, 
                           s=100, alpha=0.7, transform=ccrs.PlateCarree(),
                           edgecolors='black', linewidths=1)
    
    # 添加颜色条，使用与实际数据范围匹配的刻度
    cbar = plt.colorbar(contourf if 'contourf' in locals() else sc, 
                       ax=ax, orientation='horizontal', pad=0.05, shrink=0.8)
    
    # 根据实际数据范围动态生成合适的整数刻度
    min_tick = int(min_speed - 1) // 5 * 5  # 向下取整到最接近的5的倍数
    max_tick = int(max_speed + 1) // 5 * 5  # 向上取整到最接近的5的倍数
    if max_tick % 5 != 0:
        max_tick += 5  # 确保是5的倍数
    
    # 创建整数刻度，步长为5
    ticks = np.arange(min_tick, max_tick + 1, 5)
    print(f"[颜色条优化] 设置刻度: {ticks} m/s")
    
    cbar.set_ticks(ticks)
    cbar.set_label('极大风速 (m/s)')
    
    # 设置颜色条的范围与规范化器一致
    cbar.mappable.set_clim(vmin=min_speed - 1, vmax=max_speed + 1)
    
    # 设置标题：移动至正上方居中，字体加大
    plt.suptitle('2025年2-4月中国地区极大风速空间分布图', fontsize=18, ha='center', va='top', y=0.98)
    
    # 已删除底部文字说明框
    
    # 保存图像 - 添加时间戳确保生成新文件
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = os.path.join(output_dir, f'{region_name}_wind_distribution_{timestamp}.png')
    plt.tight_layout()  # 调整布局为默认
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"[中国边界处理] 已保存完全贴合中国国界的风速分布填色图: {output_file}")

# 移除了create_china_wind_animation函数，不再需要生成中国地区风速分布动画

def create_summary_visualization(china_data, output_dir):
    """
    创建风速统计摘要可视化
    
    Args:
        china_data: 中国地区的风速数据
        output_dir: 输出目录
    """
    # 创建风速随时间变化图
    plt.figure(figsize=(14, 7))
    
    # 按日期排序中国数据
    sorted_data = china_data.sort_values('date')
    
    # 绘制中国地区风速时间序列
    plt.plot(sorted_data['date'], sorted_data['max_wind_speed'], 'r-', marker='o', label='中国')
    
    plt.xlabel('日期')
    plt.ylabel('极大风速 (m/s)')
    plt.title('中国地区极大风速随时间变化 (2025年)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # 保存图像
    output_file = os.path.join(output_dir, 'polar_wind_time_series.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"已保存风速时间序列图: {output_file}")

def generate_wind_csv_from_nc(nc_file_path, output_csv_path):
    """
    从NC文件生成风速统计CSV文件
    
    Args:
        nc_file_path: NC文件路径
        output_csv_path: 输出CSV文件路径
    """
    print(f"[数据处理] 从NC文件生成CSV数据: {nc_file_path}")
    
    import netCDF4 as nc
    import pandas as pd
    from datetime import datetime
    
    # 读取NC文件
    ds = nc.Dataset(nc_file_path)
    
    # 打印文件信息以调试
    print(f"[数据处理] 变量列表: {list(ds.variables.keys())}")
    
    # 提取变量 - 使用更灵活的方式
    lat = ds.variables['latitude'][:]
    lon = ds.variables['longitude'][:]
    u10 = ds.variables['u10'][:]
    v10 = ds.variables['v10'][:]
    
    # 尝试不同的时间变量名
    time_var = None
    for var_name in ['time', 'valid_time', 'forecast_time']:
        if var_name in ds.variables:
            time_var = ds.variables[var_name]
            print(f"[数据处理] 使用时间变量: {var_name}")
            break
    
    if not time_var:
        print("[警告] 未找到标准时间变量，使用索引作为时间")
        times = np.arange(len(u10))
        is_time_index = True
    else:
        times = time_var[:]
        is_time_index = False
    
    # 计算风速
    wind_speed = np.sqrt(u10**2 + v10**2)
    
    # 处理时间
    dates = []
    for i, t in enumerate(times):
        if is_time_index:
            # 假设数据是按小时顺序排列的，从2025-02-04开始
            # 这是一个应急方案，实际应根据数据的真实时间范围调整
            base_date = datetime(2025, 2, 4, 0, 0, 0)
            from datetime import timedelta
            date = base_date + timedelta(hours=int(i))
        else:
            try:
                # 尝试使用netCDF4的num2date函数
                date = nc.num2date(t, time_var.units)
            except:
                # 如果失败，使用简单的索引方案
                base_date = datetime(2025, 2, 4, 0, 0, 0)
                from datetime import timedelta
                date = base_date + timedelta(hours=int(i))
        dates.append(date)
    
    print(f"[数据处理] 时间范围: 从{dates[0]}到{dates[-1]}")
    
    # 按日期分组并计算每日最大值
    daily_data = []
    
    # 按日期分组
    date_to_data = {}
    for i, date in enumerate(dates):
        date_str = date.strftime('%Y-%m-%d')
        if date_str not in date_to_data:
            date_to_data[date_str] = []
        date_to_data[date_str].append(i)
    
    print(f"[数据处理] 找到{len(date_to_data)}天的数据")
    
    # 对每天的数据计算最大值
    for date_str, indices in date_to_data.items():
        # 获取当天所有时间点的数据
        day_wind_speed = wind_speed[indices, :, :]
        
        # 计算当天最大值
        max_speed = np.max(day_wind_speed)
        
        # 找到最大值的位置
        max_pos = np.unravel_index(np.argmax(day_wind_speed), day_wind_speed.shape)
        max_time_idx, max_lat_idx, max_lon_idx = max_pos
        
        # 获取对应的经纬度
        max_lon = lon[max_lon_idx]
        max_lat = lat[max_lat_idx]
        
        # 计算平均值
        avg_speed = np.mean(day_wind_speed)
        
        # 添加到结果列表 - 使用与可视化函数匹配的字段名称
        daily_data.append({
            'date': date_str,
            'max_wind_speed': max_speed,  # 重命名为'max_wind_speed'以匹配可视化函数
            'longitude': max_lon,         # 重命名为'longitude'以匹配可视化函数
            'latitude': max_lat,          # 重命名为'latitude'以匹配可视化函数
            'avg_speed': avg_speed
        })
    
    # 创建DataFrame并保存到CSV
    df = pd.DataFrame(daily_data)
    df.to_csv(output_csv_path, index=False)
    
    print(f"[数据处理] CSV文件已生成: {output_csv_path}")
    print(f"[数据处理] 包含{len(df)}天的数据")
    
    ds.close()
    return df

def main():
    """
    主函数
    """
    print(f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("====================================")
    print("中国地区风速移动可视化程序")
    print("====================================")
    
    # 数据文件路径
    data_dir = os.path.join(os.path.dirname(__file__), 'data')
    print(f"正在检查数据目录: {data_dir}")
    
    # 输出目录
    output_dir = os.path.join(os.path.dirname(__file__), 'output')
    os.makedirs(output_dir, exist_ok=True)
    
    # 查找最新的CSV文件
    csv_files = [f for f in os.listdir(data_dir) if f.startswith('daily_max_wind_stats_with_location') and f.endswith('.csv')]
    csv_files.sort(reverse=True)
    
    csv_file = None
    if csv_files:
        csv_file = os.path.join(data_dir, csv_files[0])
        print(f"找到最新CSV文件: {csv_file}")
    
    # 自动检测并从NC文件生成数据
    # 查找NC文件
    nc_files = [f for f in os.listdir(data_dir) if f.endswith('.nc')]
    
    # 如果没有CSV文件，或者有NC文件且用户选择重新生成，则从NC文件生成
    should_generate_from_nc = False
    if not csv_file and nc_files:
        should_generate_from_nc = True
    elif nc_files and csv_file:
        # 检查CSV文件是否与最新NC文件对应
        nc_file_newest = os.path.join(data_dir, nc_files[0])
        nc_filename = os.path.splitext(nc_files[0])[0]
        
        # 如果CSV文件名中不包含NC文件名，则认为需要重新生成
        if nc_filename not in os.path.basename(csv_file):
            should_generate_from_nc = True
        else:
            # 检查NC文件是否比CSV文件更新
            nc_mtime = os.path.getmtime(nc_file_newest)
            csv_mtime = os.path.getmtime(csv_file)
            if nc_mtime > csv_mtime:
                should_generate_from_nc = True
    
    if should_generate_from_nc and nc_files:
        # 使用第一个NC文件
        nc_file = os.path.join(data_dir, nc_files[0])
        print(f"[数据处理] 检测到新NC文件: {nc_file}")
        print(f"[数据处理] 正在从NC文件生成CSV数据...")
        
        # 生成新的CSV文件名
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        csv_file = os.path.join(data_dir, f'daily_max_wind_stats_with_location_{os.path.splitext(nc_files[0])[0]}_{timestamp}.csv')
        
        try:
            # 从NC文件生成CSV
            china_data = generate_wind_csv_from_nc(nc_file, csv_file)
        except Exception as e:
            print(f"[错误] 从NC文件生成CSV数据时出错: {e}")
            import traceback
            traceback.print_exc()
            return
    else:
        # 加载数据
        print(f"正在加载数据文件: {csv_file}")
        china_data = load_wind_data(csv_file)
    
    # 如果没有中国地区的数据，退出
    if china_data.empty:
        print("错误: 没有找到中国地区的数据")
        return
    
    # 创建可视化
    print("\n开始创建可视化...")
    create_china_wind_visualization(china_data, output_dir)
    create_summary_visualization(china_data, output_dir)
    
    print("\n可视化完成!")
    print(f"所有结果已保存到: {output_dir}")

# 确保在导入之前设置中文显示
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"程序执行出错: {str(e)}")
        import traceback
        traceback.print_exc()
    finally:
        print(f"程序结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        # 确保关闭所有图形
        plt.close('all')