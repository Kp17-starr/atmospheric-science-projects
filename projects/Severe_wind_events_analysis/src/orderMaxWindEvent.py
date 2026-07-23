import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from matplotlib.colors import Normalize, ListedColormap, BoundaryNorm
from matplotlib.patheffects import withStroke
import warnings
import pandas as pd
import os
import psutil
import gc
import geopandas as gpd
from shapely.ops import unary_union
from shapely.geometry import Point

# ===================== 全局配置（复用原有配置） =====================
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False

# 内存优化参数
USE_FLOAT32 = True
CHUNK_SIZE_LAT = 100
CHUNK_SIZE_LON = 100
BATCH_SIZE = 50

# 省会坐标（复用）
'''
CAPITALS = [
    ('Beijing', 116.40, 39.90), ('Shanghai', 121.47, 31.23), ('Guangzhou', 113.23, 23.16),
    ('Shenzhen', 114.07, 22.62), ('Chengdu', 104.06, 30.67), ('Chongqing', 106.55, 29.56),
    ('Hangzhou', 120.19, 30.26), ('Nanjing', 118.78, 32.04), ('Wuhan', 114.31, 30.52),
    ('Xi\'an', 108.95, 34.27), ('Zhengzhou', 113.65, 34.76), ('Jinan', 117.00, 36.67),
    ('Shenyang', 123.38, 41.80), ('Harbin', 126.63, 45.80), ('Changchun', 125.35, 43.88),
    ('Tianjin', 117.20, 39.13), ('Lhasa', 91.13, 29.66), ('Urumqi', 87.68, 43.77),
    ('Kunming', 102.73, 25.04), ('Hohhot', 111.65, 40.82)
]
'''
CAPITALS = [
    # 直辖市
    ('Beijing', 116.40, 39.90),          # 北京
    ('Shanghai', 121.47, 31.23),         # 上海
    ('Tianjin', 117.20, 39.13),          # 天津
    ('Chongqing', 106.55, 29.56),        # 重庆
    
    # 东部沿海省份
    ('Guangzhou', 113.23, 23.16),        # 广东 - 广州
    ('Shenzhen', 114.07, 22.62),         # 广东 - 深圳（补充，非省会但核心城市）
    ('Hangzhou', 120.19, 30.26),         # 浙江 - 杭州
    ('Nanjing', 118.78, 32.04),          # 江苏 - 南京
    ('Jinan', 117.00, 36.67),            # 山东 - 济南
    ('Fuzhou', 119.30, 26.08),           # 福建 - 福州
    ('Taipei', 121.56, 25.03),           # 台湾 - 台北
    ('Haikou', 110.35, 20.02),           # 海南 - 海口
    ('Guiyang', 106.71, 26.57),          # 贵州 - 贵阳（新增）
    ('Nanning', 108.32, 22.82),          # 广西 - 南宁（新增）
    
    # 中部省份
    ('Wuhan', 114.31, 30.52),            # 湖北 - 武汉
    ('Zhengzhou', 113.65, 34.76),        # 河南 - 郑州
    ('Changsha', 112.98, 28.19),         # 湖南 - 长沙
    ('Hefei', 117.27, 31.86),            # 安徽 - 合肥
    ('Nanchang', 115.89, 28.68),         # 江西 - 南昌
    ('Taiyuan', 112.55, 37.87),          # 山西 - 太原
    
    # 东北省份
    ('Shenyang', 123.38, 41.80),         # 辽宁 - 沈阳
    ('Harbin', 126.63, 45.80),           # 黑龙江 - 哈尔滨
    ('Changchun', 125.35, 43.88),        # 吉林 - 长春
    
    # 西部省份
    ('Chengdu', 104.06, 30.67),          # 四川 - 成都
    ('Xi\'an', 108.95, 34.27),           # 陕西 - 西安
    ('Kunming', 102.73, 25.04),          # 云南 - 昆明
    ('Lanzhou', 103.82, 36.05),          # 甘肃 - 兰州
    ('Xining', 101.77, 36.62),           # 青海 - 西宁
    ('Yinchuan', 106.27, 38.47),         # 宁夏 - 银川
    ('Urumqi', 87.68, 43.77),            # 新疆 - 乌鲁木齐
    ('Lhasa', 91.13, 29.66),             # 西藏 - 拉萨
    ('Hohhot', 111.65, 40.82),           # 内蒙古 - 呼和浩特
    
    # 特别行政区
    ('Hong Kong', 114.17, 22.28),        # 香港
    ('Macau', 113.54, 22.19)             # 澳门
]

# ===================== 工具函数（复用+新增） =====================
def print_memory_usage(tag=""):
    """打印内存使用情况"""
    process = psutil.Process(os.getpid())
    mem = process.memory_info().rss / 1024 / 1024
    print(f"📊 [{tag}] 当前内存使用：{mem:.2f} MB")

def get_dimension_size(ds, dim_name):
    """获取数据集维度大小"""
    return ds.dims.get(dim_name, 0)

def ensure_dataset(ds_or_da, var_name='wind_speed'):
    """确保返回Dataset类型"""
    if isinstance(ds_or_da, xr.DataArray):
        return ds_or_da.to_dataset(name=var_name)
    elif isinstance(ds_or_da, xr.Dataset):
        return ds_or_da
    else:
        raise TypeError(f"输入类型错误，应为Dataset/DataArray，实际为{type(ds_or_da)}")

def create_china_province_mask(lon_grid, lat_grid):
    """生成精确中国省区划掩码"""
    import cartopy.io.shapereader as shapereader
    shp_filename = shapereader.natural_earth(
        resolution='10m', category='cultural', name='admin_1_states_provinces'
    )
    reader = shapereader.Reader(shp_filename)
    provinces = reader.records()
    
    china_polygons = []
    for prov in provinces:
        if prov.attributes['admin'] == 'China':
            geom = prov.geometry
            if geom.geom_type == 'Polygon':
                china_polygons.append(geom)
            elif geom.geom_type == 'MultiPolygon':
                for poly in geom.geoms:
                    china_polygons.append(poly)
    
    china_union = unary_union(china_polygons)
    lon_flat = lon_grid.flatten()
    lat_flat = lat_grid.flatten()
    mask_flat = np.zeros(lon_flat.shape, dtype=bool)
    
    for i in range(len(lon_flat)):
        point = Point(lon_flat[i], lat_flat[i])
        if china_union.contains(point):
            mask_flat[i] = True
    
    return mask_flat.reshape(lon_grid.shape)

# ===================== 核心函数：计算前5%极大风速频次 =====================
import numpy as np
import xarray as xr
import gc

# 定义分块大小（可根据内存调整）
CHUNK_SIZE_LAT = 50
CHUNK_SIZE_LON = 50

# 辅助函数（确保代码可独立运行）
def ensure_dataset(ds, var_name):
    """确保输入是Dataset且包含指定变量"""
    if isinstance(ds, xr.DataArray):
        ds = ds.to_dataset(name=var_name)
    if var_name not in ds:
        raise ValueError(f"数据集必须包含变量: {var_name}")
    return ds

def get_dimension_size(ds, dim_name):
    """安全获取维度大小"""
    return ds.dims.get(dim_name, 0)

def print_memory_usage(stage):
    """打印内存使用情况"""
    process = psutil.Process()
    mem = process.memory_info().rss / 1024 / 1024
    print(f"📊 {stage} 内存使用: {mem:.2f} MB")

# ===================== 核心函数：计算每日格点间前5%极大风速频次 =====================
def calculate_top5_percent_frequency(ds_daily_max):
    """
    计算1979-2025年4月每日所有格点日最大风速排序前5%的频次
    逻辑：每日对全球格点风速排序，前5%的格点计1次事件，最终统计每个格点的总事件数
    参数：ds_daily_max - 包含1979-2025年4月日最大风速的Dataset
    返回：各格点前5%极大风速事件发生频次的DataArray
    """
    ds_daily_max = ensure_dataset(ds_daily_max, 'wind_speed')
    print("\n🔍 开始计算每日格点间前5%极大风速频次...")
    print_memory_usage("计算频次前")
    
    # 1. 提取风速数据和维度信息（自动适配维度顺序）
    wind_da = ds_daily_max['wind_speed']
    # 自动识别维度顺序
    lat_dim = 'lat' if 'lat' in wind_da.dims else 'latitude'
    lon_dim = 'lon' if 'lon' in wind_da.dims else 'longitude'
    time_dim = 'time' if 'time' in wind_da.dims else 'Time'
    
    # 打印维度信息（帮助调试）
    print(f"📌 数据维度顺序：{wind_da.dims}")
    print(f"📌 纬度维度：{lat_dim} | 经度维度：{lon_dim} | 时间维度：{time_dim}")
    
    # 2. 基础信息准备
    lat_size = wind_da.sizes[lat_dim]
    lon_size = wind_da.sizes[lon_dim]
    time_size = wind_da.sizes[time_dim]
    total_grid_points = lat_size * lon_size  # 总格点数
    top5_threshold_daily = int(np.ceil(total_grid_points * 0.05))  # 每日前5%的格点数阈值
    print(f"📅 总时间步数：{time_size} | 总格点数：{total_grid_points} | 每日前5%阈值：{top5_threshold_daily}个格点")
    
    # 初始化频次数组（每个格点的事件数）
    freq_data = np.zeros((lat_size, lon_size), dtype=np.int16)  # 用int16节省内存
    
    # 3. 双重分块：先分经纬度块，再分时间块
    # 3.1 生成经纬度分块（记录每个块的实际起止索引）
    lat_blocks = []
    for i in range(0, lat_size, CHUNK_SIZE_LAT):
        start = i
        end = min(i + CHUNK_SIZE_LAT, lat_size)
        lat_blocks.append({'slice': slice(start, end), 'size': end - start})
    
    lon_blocks = []
    for i in range(0, lon_size, CHUNK_SIZE_LON):
        start = i
        end = min(i + CHUNK_SIZE_LON, lon_size)
        lon_blocks.append({'slice': slice(start, end), 'size': end - start})
    
    # 3.2 遍历每个经纬度块
    total_lon_lat_batches = len(lat_blocks) * len(lon_blocks)
    current_lon_lat_batch = 0
    
    for lat_block in lat_blocks:
        lat_slice = lat_block['slice']
        lat_block_size = lat_block['size']
        
        for lon_block in lon_blocks:
            lon_slice = lon_block['slice']
            lon_block_size = lon_block['size']
            
            current_lon_lat_batch += 1
            print(f"\n🔄 处理经纬度块 {current_lon_lat_batch}/{total_lon_lat_batches}")
            print(f"   - 纬度范围：{lat_slice.start}~{lat_slice.stop}（实际{lat_block_size}行）")
            print(f"   - 经度范围：{lon_slice.start}~{lon_slice.stop}（实际{lon_block_size}列）")
            
            # 提取当前经纬度块的风速数据（按维度名索引，不依赖顺序）
            wind_lonlat_chunk = wind_da.isel({
                lat_dim: lat_slice,
                lon_dim: lon_slice
            })
            
            # 转换为标准维度顺序 [lat, lon, time]（核心修复！）
            wind_lonlat_chunk = wind_lonlat_chunk.transpose(lat_dim, lon_dim, time_dim)
            
            # 生成时间分块（避免内存溢出）
            time_chunks = []
            for i in range(0, time_size, 100):
                end = min(i + 100, time_size)
                time_chunks.append(slice(i, end))
            
            # 3.3 遍历时间块
            total_time_batches = len(time_chunks)
            current_time_batch = 0
            
            for time_slice in time_chunks:
                current_time_batch += 1
                print(f"  ▶ 处理时间批次 {current_time_batch}/{total_time_batches}（time:{time_slice.start}~{time_slice.stop}）")
                
                # 提取当前经纬度+时间块的风速数据
                wind_chunk = wind_lonlat_chunk.isel({time_dim: time_slice}).values  # [lat, lon, time]
                current_time_size = wind_chunk.shape[2]
                
                # 遍历每日数据
                for t_idx in range(current_time_size):
                    # 步骤1：获取当日全局风速数据，计算前5%阈值（保证全局对比的公平性）
                    global_time_idx = time_slice.start + t_idx
                    daily_wind_global = wind_da.isel({time_dim: global_time_idx})
                    # 转换为标准维度顺序 [lat, lon]
                    daily_wind_global = daily_wind_global.transpose(lat_dim, lon_dim).values
                    
                    # 扁平化全局数据并剔除NaN
                    daily_wind_flat_global = daily_wind_global.flatten()
                    valid_mask_global = ~np.isnan(daily_wind_flat_global)
                    valid_wind_global = daily_wind_flat_global[valid_mask_global]
                    
                    if len(valid_wind_global) == 0:
                        continue  # 当日无有效数据，跳过
                    
                    # 计算当日全局前5%风速阈值
                    valid_wind_sorted = np.sort(valid_wind_global)[::-1]  # 降序
                    actual_threshold = min(top5_threshold_daily, len(valid_wind_sorted))
                    top5_value_daily = valid_wind_sorted[actual_threshold - 1] if actual_threshold > 0 else np.nan
                    
                    # 步骤2：判断当前经纬度块内的格点是否达标
                    daily_wind_chunk = wind_chunk[:, :, t_idx]  # [lat, lon]
                    
                    # 强制裁剪到目标大小（最终保障）
                    daily_wind_chunk = daily_wind_chunk[:lat_block_size, :lon_block_size]
                    
                    # 标记达标格点（排除NaN）
                    is_top5 = np.full((lat_block_size, lon_block_size), False, dtype=bool)
                    valid_chunk_mask = ~np.isnan(daily_wind_chunk)
                    is_top5[valid_chunk_mask] = daily_wind_chunk[valid_chunk_mask] >= top5_value_daily
                    
                    # 步骤3：精准映射到全局频次数组
                    # 1. 创建临时全局布尔矩阵（全False）
                    is_top5_global = np.zeros((lat_size, lon_size), dtype=bool)
                    # 2. 计算当前块在全局中的位置
                    lat_start = lat_slice.start
                    lat_end = lat_slice.start + lat_block_size
                    lon_start = lon_slice.start
                    lon_end = lon_slice.start + lon_block_size
                    # 3. 赋值（仅填充当前块的有效区域）
                    is_top5_global[lat_start:lat_end, lon_start:lon_end] = is_top5
                    
                    # 累加频次
                    freq_data[is_top5_global] += 1
                
                # 释放内存
                del wind_chunk
                gc.collect()
            
            # 释放当前经纬度块的内存
            del wind_lonlat_chunk
            gc.collect()
    
    # 4. 生成频次DataArray
    freq_da = xr.DataArray(
        data=freq_data,
        dims=[lat_dim, lon_dim],
        coords={
            lat_dim: ds_daily_max[lat_dim].values,
            lon_dim: ds_daily_max[lon_dim].values
        },
        attrs={
            'long_name': '1979-2025年4月每日格点间前5%极大风速事件频次',
            'units': '次',
            'note': f'每日对所有格点风速排序，前{top5_threshold_daily}个格点计1次事件，统计各格点总事件数',
            'total_days': time_size,
            'total_grid_points': total_grid_points,
            'daily_top5_threshold': top5_threshold_daily
        }
    )
    
    print_memory_usage("计算频次后")
    print(f"✅ 频次计算完成！")
    print(f"   - 频次范围：{freq_da.min().values} ~ {freq_da.max().values} 次")
    print(f"   - 平均频次：{freq_da.mean().values:.1f} 次")
    
    return freq_da
# ===================== 新增：保存频次结果到NetCDF文件 =====================
def save_frequency_to_netcdf(freq_da, save_path='wind_top5_frequency.nc', encoding=None):
    """
    将大风频次计算结果保存为NetCDF文件
    参数：
        freq_da - 频次DataArray
        save_path - 保存路径（默认：wind_top5_frequency.nc）
        encoding - 编码配置（可选，用于优化存储）
    """
    # 1. 设置默认编码（优化存储）
    if encoding is None:
        lat_dim = 'lat' if 'lat' in freq_da.dims else 'latitude'
        lon_dim = 'lon' if 'lon' in freq_da.dims else 'longitude'
        encoding = {
            freq_da.name if freq_da.name else 'wind_top5_frequency': {
                'dtype': 'int16',  # 用int16节省空间
                'zlib': True,      # 启用压缩
                'complevel': 4     # 压缩级别（1-9，4为平衡）
            },
            lat_dim: {'dtype': 'float32'},
            lon_dim: {'dtype': 'float32'}
        }
    
    # 2. 转换为Dataset（方便保存）
    if isinstance(freq_da, xr.DataArray):
        # 给DataArray命名（如果未命名）
        if freq_da.name is None:
            freq_da.name = 'wind_top5_frequency'
        freq_ds = freq_da.to_dataset()
    
    # 3. 添加全局属性
    freq_ds.attrs = {
        'title': '1979-2025年4月每日格点间前5%极大风速事件频次',
        'institution': '用户自定义',
        'source': '日最大风速数据计算得到',
        'history': f'Created on {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")}',
        'references': '',
        'comment': '每日对所有格点风速排序，前5%的格点计1次事件，统计各格点总事件数'
    }
    
    # 4. 保存文件
    try:
        # 检查保存目录是否存在，不存在则创建
        save_dir = os.path.dirname(save_path)
        if save_dir and not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        # 保存NetCDF文件
        freq_ds.to_netcdf(
            path=save_path,
            mode='w',
            encoding=encoding,
            engine='netcdf4'  # 指定引擎，保证兼容性
        )
        print(f"\n💾 频次结果已成功保存至：{os.path.abspath(save_path)}")
        
        # 验证文件是否保存成功
        if os.path.exists(save_path):
            file_size = os.path.getsize(save_path) / 1024 / 1024
            print(f"📄 文件大小：{file_size:.2f} MB")
        else:
            print("❌ 文件保存失败：文件不存在")
            
    except Exception as e:
        print(f"\n❌ 保存NetCDF文件时出错：{str(e)}")
        raise
# ===================== 绘图函数：极大风速频次分布图 =====================
def plot_top5_frequency_map(freq_da, save_dir='./MaxWindfrequency/', 
                            china_shp_path=r'.\data\shp\bou1_4l.shp',
                            prov_shp_path='./data/shp/cn_prov25.shp'):
    """
    绘制1979-2025年4月极大风速（前5%）频次分布图
    """
    os.makedirs(save_dir, exist_ok=True)

    print(f"freq_da.values=={freq_da.values}")
    
    # 地图配置
    CHINA_LON_RANGE = [70, 140]
    CHINA_LAT_RANGE = [15, 60]
    proj = ccrs.PlateCarree()
    data_proj = ccrs.PlateCarree()
    
    # 1. 数据预处理
    lon = freq_da['lon'].values
    lat = freq_da['lat'].values
    freq_data=freq_da['wind_top5_frequency'].values
    #freq_data = freq_da.values.astype(np.float32)
    
    # 修正经纬度倒序
    if lon[0] > lon[-1]:
        lon = lon[::-1]
        freq_data = freq_data[:, ::-1]
    if lat[0] > lat[-1]:
        lat = lat[::-1]
        freq_data = freq_data[::-1, :]
    
    # 生成网格和中国掩码
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    china_mask = create_china_province_mask(lon_grid, lat_grid)
    freq_data_masked = np.ma.masked_invalid(freq_data)
    freq_data_masked = np.ma.masked_where(~china_mask, freq_data_masked)
    
    # 2. 颜色配置（暖色调，突出高频次区域）
    max_freq = int(freq_data_masked.max())
    bounds = np.arange(0, max_freq + 5, 5)  # 按5次为间隔分档
    cmap_base = plt.cm.YlOrRd  # 黄-橙-红渐变（适合频次分布）
    colors = cmap_base(np.linspace(0, 1, len(bounds)))
    cmap_custom = ListedColormap(colors)
    norm = BoundaryNorm(bounds, cmap_custom.N)
    
    # 3. 绘图
    fig = plt.figure(figsize=(16, 12))
    ax = plt.axes(projection=proj)
    ax.set_extent(CHINA_LON_RANGE + CHINA_LAT_RANGE, crs=data_proj)
    
    # 填色图
    contourf = ax.contourf(
        lon_grid, lat_grid, freq_data_masked,
        levels=bounds, cmap=cmap_custom, norm=norm,
        transform=data_proj, alpha=1.0, antialiased=True, zorder=1
    )
    
    # 绘制边界（优先读取本地shp，兼容原有逻辑）
    try:
        china_gdf = gpd.read_file(china_shp_path)
        prov_gdf = gpd.read_file(prov_shp_path)
        # 省界（灰色）
        prov_gdf.plot(
            ax=ax, facecolor='none', edgecolor='gray', linewidth=1,
            transform=data_proj, zorder=9
        )
        # 国界（红色）
        china_gdf.plot(
            ax=ax, facecolor='none', edgecolor='red', linewidth=1.5,
            transform=data_proj, zorder=10
        )
    except:
        # 降级使用cartopy自带边界
        ax.add_feature(cfeature.NaturalEarthFeature(
            category='cultural', name='admin_0_countries', scale='10m',
            facecolor='none', edgecolor='red', linewidth=1.5
        ), zorder=10)
        ax.add_feature(cfeature.NaturalEarthFeature(
            category='cultural', name='admin_1_states_provinces', scale='10m',
            facecolor='none', edgecolor='gray', linewidth=0.8
        ), zorder=9)
    
    # 标注省会
    stroke_effect = withStroke(linewidth=3, foreground='white')
    for city, lon_c, lat_c in CAPITALS:
        if CHINA_LON_RANGE[0] <= lon_c <= CHINA_LON_RANGE[1] and CHINA_LAT_RANGE[0] <= lat_c <= CHINA_LAT_RANGE[1]:
            ax.plot(lon_c, lat_c, 'ko', markersize=4, transform=data_proj, zorder=8)
            ax.text(lon_c + 0.3, lat_c + 0.3, city, fontsize=10, transform=data_proj,
                    color='black', path_effects=[stroke_effect], zorder=8)
    
    # 经纬度刻度
    gl = ax.gridlines(
        crs=data_proj, draw_labels=True, linewidth=0.8,
        color='gray', alpha=0.6, linestyle='--',
        xlocs=np.arange(70, 141, 10), ylocs=np.arange(20, 61, 10)
    )
    gl.top_labels = False
    gl.right_labels = False
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'fontsize': 12}
    gl.ylabel_style = {'fontsize': 12}
    

    # 南海诸岛小图
    # 在计算南海小图位置时，改用子图内部的归一化坐标
    ax_pos = ax.get_position()
    # 小图宽度和高度设为子图自身的15%和20%
    sub_width = ax_pos.width * 0.25
    sub_height = ax_pos.height * 0.3
    nh_left = ax_pos.x1 -0.085-0.005  # 子图右边界 - 小图宽度 - 微调偏移
    nh_bottom = ax_pos.y0 -0.07+0.0175+0.055 +0.01375 +0.00375   # 子图下边界 + 微调偏移
    print(f"nh_left:{nh_left} nh_bottom:{nh_bottom} sub_width:{sub_width} sub_height:{sub_height}")
    ax_nanhai = fig.add_axes([nh_left, nh_bottom, sub_width, sub_height], projection=proj)               
    #ax_nanhai.set_extent([107, 122, 0, 22], crs=data_proj)
    #ax_nanhai = fig.add_axes([0.78, 0.15, 0.15, 0.2], projection=proj)
    ax_nanhai.set_extent([105, 125, 0, 25], crs=data_proj)
    ax_nanhai.contourf(
        lon_grid, lat_grid, freq_data_masked,
        levels=bounds, cmap=cmap_custom, norm=norm,
        transform=data_proj, alpha=1.0, antialiased=True, zorder=1
    )
    try:
        '''
        ax_nanhai.add_feature(cfeature.NaturalEarthFeature(
            category='cultural', name='admin_0_countries', scale='10m',
            facecolor='none', edgecolor='red', linewidth=1.5
        ), zorder=10)
        '''
        prov_gdf.plot(
                ax=ax_nanhai, facecolor='none', edgecolor='gray', linewidth=1.5,
                transform=data_proj, zorder=9
            )
        china_gdf.plot(
                ax=ax_nanhai, facecolor='none', edgecolor='red', linewidth=1.5,
                transform=data_proj, zorder=10
            )
    except:
        pass
    ax_nanhai.set_title("South China Sea Islands", fontsize=10)
    sparse_ticks = [0,25,50,100,200,300,400,500,600,700,780]
    # 颜色条
    cbar = plt.colorbar(
        contourf, ax=ax, orientation='horizontal', pad=0.08,
        shrink=0.75, aspect=50, location='bottom', ticks=sparse_ticks
    )
    cbar.set_label(
        'Frequency of Extreme Wind Speed (Top 5%) | 1979-2025 April (Times)',
        fontsize=14, labelpad=10, y=0.5
    )
    cbar.ax.tick_params(labelsize=12)
    
    # 标题
    ax.set_title(
        'Frequency Distribution of Extreme Daily Maximum Wind Speed (Top 5%)\nChina Region | April 1979-2025',
        fontsize=18, fontweight='bold', pad=20
    )
    
    # 保存图片
    save_path = os.path.join(save_dir, 'china_wind_top5_frequency_1979-2025_april.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # 清理内存
    del freq_data, freq_data_masked, lon_grid, lat_grid, china_mask
    gc.collect()
    
    print(f"✅ 极大风速频次分布图已保存：{save_path}")
    return save_path

# ===================== 主执行流程 =====================
if __name__ == "__main__":
    # 1. 读取原有代码生成的日最大风速数据（或重新计算）
    # 方式1：如果已有预处理好的ds_daily_max文件，直接加载
    ds_daily_max = xr.open_dataset("dailyMax.nc")
    
    # 方式2：重新计算（复用原有数据读取逻辑）
    #from max_wind_fg10_order_plot10_13 import load_and_preprocess_nc, calculate_all_daily_max_wind  # 替换为你的原代码文件名
    
    # 请修改为你的NC文件路径
    #nc_file_path = r"E:\yy_reading\code\data\merge\era5_wind_fg10_1979_2025mon4.nc"
    
    try:
        # 步骤1：读取并预处理数据（仅保留4月）
        #ds = load_and_preprocess_nc(nc_file_path)
        
        # 步骤2：计算日最大风速
        #ds_daily_max = calculate_all_daily_max_wind(ds)
        #del ds
        #gc.collect()
        
        # 步骤3：计算前5%极大风速频次
        #freq_da = calculate_top5_percent_frequency(ds_daily_max)
        # 2. 保存到NetCDF文件（核心新增功能）
        '''
        save_frequency_to_netcdf(
            freq_da,
            save_path='results/wind_top5_frequency_1979_2025.nc',  # 自定义保存路径
            encoding=None  # 使用默认编码配置
        )
        '''
        # 方式1：如果已有预处理好的ds_daily_max文件，直接加载
        freq_da = xr.open_dataset("results/wind_top5_frequency_1979_2025.nc")

        # 步骤4：绘制频次分布图
        plot_top5_frequency_map(freq_da)
        
        print("\n🎉 极大风速频次分析完成！")
        print_memory_usage("最终状态")
        
    except Exception as e:
        print(f"\n❌ 处理出错：{e}")
        import traceback
        traceback.print_exc()
    finally:
        gc.collect()