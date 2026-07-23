import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io.shapereader import Reader, natural_earth
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from matplotlib.colors import Normalize, ListedColormap, BoundaryNorm
from matplotlib.patheffects import withStroke
from scipy.ndimage import zoom, gaussian_filter
from scipy.interpolate import griddata
from scipy.spatial import ConvexHull
from shapely.geometry import Point, Polygon
import warnings
from datetime import datetime
import cftime
import pandas as pd
import os
import time  # 新增：计时用

warnings.filterwarnings('ignore')

# -------------------------- 全局配置 --------------------------
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 内存优化配置
DOWNSAMPLE_FACTOR = 1  # 数据降采样因子（1=不降采样，2=降采样为1/2）
CHUNK_SIZE = 1000      # 分块计算的时间维度块大小

# -------------------------- 省会经纬度数据 --------------------------
CAPITALS = [
    ('北京', 116.40, 39.90), ('上海', 121.47, 31.23), ('广州', 113.23, 23.16),
    ('深圳', 114.07, 22.62), ('成都', 104.06, 30.67), ('重庆', 106.55, 29.56),
    ('杭州', 120.19, 30.26), ('南京', 118.78, 32.04), ('武汉', 114.31, 30.52),
    ('西安', 108.95, 34.27), ('郑州', 113.65, 34.76), ('济南', 117.00, 36.67),
    ('沈阳', 123.38, 41.80), ('哈尔滨', 126.63, 45.80), ('长春', 125.35, 43.88),
    ('天津', 117.20, 39.13), ('拉萨', 91.13, 29.66), ('乌鲁木齐', 87.68, 43.77),
    ('昆明', 102.73, 25.04), ('呼和浩特', 111.65, 40.82)
]

# -------------------------- 1. 数据读取与预处理（内存优化版） --------------------------
def load_and_preprocess_nc(nc_path):
    """读取NC文件并统一维度命名和时间格式，增加内存优化"""
    # 使用分块读取，避免一次性加载全部数据
    ds = xr.open_dataset(nc_path, decode_times=True, chunks={'time': CHUNK_SIZE})
    rename_dict = {}
    if 'longitude' in ds.dims: rename_dict['longitude'] = 'lon'
    if 'latitude' in ds.dims: rename_dict['latitude'] = 'lat'
    if 'valid_time' in ds.dims: rename_dict['valid_time'] = 'time'
    if rename_dict: ds = ds.rename(rename_dict)

    # 统一时间格式为pd.DatetimeIndex
    if not isinstance(ds['time'].indexes['time'], pd.DatetimeIndex):
        time_vals = ds['time'].values
        converted_times = []
        for t in time_vals:
            if isinstance(t, cftime.datetime):
                converted_times.append(datetime(t.year, t.month, t.day, t.hour, t.minute))
            elif isinstance(t, np.datetime64):
                converted_times.append(pd.to_datetime(t).to_pydatetime())
            else:
                converted_times.append(datetime.strptime(str(t)[:19], '%Y-%m-%d %H:%M:%S'))
        ds['time'] = pd.DatetimeIndex(converted_times)
    
    # 筛选1979-2025年数据
    ds = ds.sel(time=slice('1979-01-01', '2025-12-31'))
    
    # 可选：数据降采样，降低内存占用
    if DOWNSAMPLE_FACTOR > 1:
        ds = ds.coarsen(lat=DOWNSAMPLE_FACTOR, lon=DOWNSAMPLE_FACTOR, boundary='trim').mean()
        print(f"✅ 数据已降采样{str(DOWNSAMPLE_FACTOR)}倍，新维度：{ds.dims}")
    
    assert isinstance(ds['time'].indexes['time'], pd.DatetimeIndex), "时间维度转换失败！"
    print(f"✅ 数据时间范围：{ds['time'].min()} 至 {ds['time'].max()}")
    print(f"✅ 数据维度：{ds.dims}")
    return ds

# -------------------------- 2. 计算1979-2025年所有日最大风速（内存优化） --------------------------
def calculate_all_daily_max_wind(ds):
    """计算1979-2025年每一天的日最大风速，使用分块计算"""
    # 计算风速
    ds['wind_speed'] = np.sqrt(ds['u10']**2 + ds['v10']**2)
    
    # 按日聚合计算最大值（使用分块计算）
    try:
        ds_daily_max = ds['wind_speed'].resample(time='1D').max(dim='time', skipna=True).compute()
    except Exception as e:
        print(f"⚠️ 常规resample失败，使用groupby方式：{e}")
        ds['date'] = ds['time'].dt.floor('D')
        ds_daily_max = ds.groupby('date')['wind_speed'].max(dim='time').compute()
        ds_daily_max = ds_daily_max.rename({'date': 'time'})
    
    # 确保时间格式正确
    ds_daily_max['time'] = pd.DatetimeIndex(ds_daily_max['time'].values)
    print(f"✅ 日最大风速计算完成，共{len(ds_daily_max['time'])}天数据")
    print(f"✅ 日最大风速数据大小：{ds_daily_max.nbytes/1024/1024:.2f} MB")
    return ds_daily_max

# -------------------------- 3. 计算全局排位和百分比（内存优化版） --------------------------
def calculate_global_rank_percent(ds_daily_max):
    """
    内存优化版：逐格点计算排位百分比，不创建完整的order数组
    - 直接计算每个格点的order_percent，避免存储大数组
    - 使用原地操作，降低内存占用
    """
    print("\n🔍 开始计算1979-2025年全局排位（内存优化版）...")
    print(f"🔍 总天数：{len(ds_daily_max['time'])}")
    print(f"🔍 数据维度：lat={len(ds_daily_max['lat'])}, lon={len(ds_daily_max['lon'])}")
    
    # 获取数据数组和维度信息
    wind_data = ds_daily_max.values  # shape: (time, lat, lon)
    time_dim = ds_daily_max.dims.index('time')
    
    # 统一调整维度顺序为 (lat, lon, time) 方便逐格点计算
    if time_dim == 0:
        wind_data = np.transpose(wind_data, (1, 2, 0))
    lat_num, lon_num, total_days = wind_data.shape
    
    # 初始化排位百分比数组（只创建这一个数组，不创建order数组）
    order_percent_data = np.full((lat_num, lon_num, total_days), np.nan, dtype=np.float32)  # 使用float32降低内存
    
    # 逐格点计算排位百分比
    start_time = time.time()
    processed = 0
    total_points = lat_num * lon_num
    
    for i in range(lat_num):
        for j in range(lon_num):
            point_wind = wind_data[i, j, :]
            
            # 跳过全NaN的格点
            if np.all(np.isnan(point_wind)):
                continue
            
            # 从小到大排序，计算每个值的排位
            sorted_indices = np.argsort(point_wind)
            rank = np.zeros(total_days, dtype=np.float32)
            for rank_idx, val_idx in enumerate(sorted_indices):
                rank[val_idx] = rank_idx + 1  # 位次从1开始
            
            # 直接计算排位百分比，不保存order数组
            order_percent = (rank - 1) / (total_days - 1) * 100
            order_percent_data[i, j, :] = order_percent
            
            # 进度提示
            processed += 1
            if processed % 1000 == 0:
                print(f"🔄 已处理{processed}/{total_points}个格点 ({processed/total_points*100:.1f}%)")
    
    # 恢复原始维度顺序
    if time_dim == 0:
        order_percent_data = np.transpose(order_percent_data, (2, 0, 1))
    
    # 添加排位百分比变量到数据集（只添加这一个变量）
    ds_daily_max['order_percent'] = xr.DataArray(
        order_percent_data, 
        dims=ds_daily_max.dims, 
        coords=ds_daily_max.coords,
        dtype=np.float32  # 使用float32节省内存
    )
    
    # 填充NaN为0
    ds_daily_max['order_percent'] = ds_daily_max['order_percent'].fillna(0)
    
    # 清理内存
    del wind_data, order_percent_data
    import gc
    gc.collect()
    
    end_time = time.time()
    print(f"✅ 全局排位计算完成，耗时{end_time-start_time:.2f}秒")
    print(f"✅ 排位百分比范围：{ds_daily_max['order_percent'].min().values:.2f}% ~ {ds_daily_max['order_percent'].max().values:.2f}%")
    print(f"✅ 最终数据占用内存：{ds_daily_max.nbytes/1024/1024:.2f} MB")
    
    return ds_daily_max

# -------------------------- 4. 筛选2025年4月10-13日数据 --------------------------
def select_2025_april_data(ds_rank):
    """筛选2025年4月10-13日的排位百分比数据"""
    target_dates = pd.to_datetime([
        '2025-04-10', '2025-04-11', '2025-04-12', '2025-04-13'
    ])
    
    # 筛选目标日期数据
    ds_2025_april = ds_rank.sel(time=target_dates, method='nearest')
    
    # 验证有效日期
    valid_dates = [d for d in ds_2025_april['time'].values if pd.to_datetime(d) in target_dates]
    if not valid_dates:
        raise ValueError(f"❌ 无2025年4月10-13日数据！")
    
    print(f"✅ 筛选出2025年4月有效日期：{[pd.to_datetime(d).strftime('%Y-%m-%d') for d in valid_dates]}")
    # 只保留需要的变量，进一步清理内存
    ds_2025_april = ds_2025_april[['order_percent']]
    return ds_2025_april

# -------------------------- 5. 插值异常值修复 --------------------------
def fix_interpolation_outliers(zi, valid_data, convex_hull_mask=None):
    min_valid = valid_data.min()
    max_valid = valid_data.max()
    print(f"[异常修复] 原始数据范围：{min_valid:.2f}% ~ {max_valid:.2f}%")
    zi_clipped = np.clip(zi, min_valid, max_valid)
    print(f"[异常修复] 截断后范围：{zi_clipped.min():.2f}% ~ {zi_clipped.max():.2f}%")
    if convex_hull_mask is not None:
        zi_clipped[~convex_hull_mask] = np.nan
        print(f"[异常修复] 凸包外区域已设为NaN")
    return zi_clipped

def create_convex_hull_mask(xi, yi, lon_valid, lat_valid):
    if len(lon_valid) < 3:
        print(f"[凸包警告] 有效点不足3个，无法创建凸包，使用矩形掩码")
        return (xi >= lon_valid.min()) & (xi <= lon_valid.max()) & (yi >= lat_valid.min()) & (yi <= lat_valid.max())
    points = np.vstack((lon_valid, lat_valid)).T
    hull = ConvexHull(points)
    hull_polygon = Polygon(points[hull.vertices])
    xi_flat = xi.ravel()
    yi_flat = yi.ravel()
    in_hull = np.array([hull_polygon.contains(Point(x, y)) for x, y in zip(xi_flat, yi_flat)])
    return in_hull.reshape(xi.shape)

# -------------------------- 6. 快速创建中国掩码 --------------------------
def create_china_mask_fast(xi, yi, downsample_factor=10):
    """快速创建中国区域掩码，大幅提升效率"""
    start_time = time.time()
    
    # 加载国界数据
    shpfilename = natural_earth(resolution='10m', category='cultural', name='admin_0_countries')
    reader = Reader(shpfilename)
    countries = reader.records()
    china_geometries = [country.geometry for country in countries if country.attributes.get('NAME', '') in ['China', 'Taiwan']]
    if not china_geometries:
        print(f"[边界警告] 未找到中国国界数据，使用矩形掩码")
        return (xi >= 73) & (xi <= 135) & (yi >= 18) & (yi <= 53)
    
    # 降采样网格
    orig_shape = xi.shape
    downsampled_rows = orig_shape[0] // downsample_factor
    downsampled_cols = orig_shape[1] // downsample_factor
    
    xi_down = np.linspace(xi.min(), xi.max(), downsampled_cols)
    yi_down = np.linspace(yi.min(), yi.max(), downsampled_rows)
    xi_down_grid, yi_down_grid = np.meshgrid(xi_down, yi_down)
    
    # 降采样网格创建掩码
    down_mask = np.zeros((downsampled_rows, downsampled_cols), dtype=bool)
    for i in range(downsampled_rows):
        for j in range(downsampled_cols):
            point = Point(xi_down_grid[i, j], yi_down_grid[i, j])
            if any(geom.contains(point) for geom in china_geometries):
                down_mask[i, j] = True
    
    # 升采样回原尺寸
    zoom_rows = orig_shape[0] / downsampled_rows
    zoom_cols = orig_shape[1] / downsampled_cols
    china_mask = zoom(down_mask.astype(float), (zoom_rows, zoom_cols), order=1)
    china_mask = (china_mask > 0.4)
    
    # 强制形状匹配
    if china_mask.shape != orig_shape:
        china_mask = china_mask[:orig_shape[0], :orig_shape[1]]
    
    end_time = time.time()
    print(f"[边界处理] 掩码创建耗时：{end_time - start_time:.2f}秒（降采样{downsample_factor}倍）")
    return china_mask

# -------------------------- 7. 调整网格标注偏移 --------------------------
def adjust_grid_label_offset(gl, lon_offset=20, lat_offset=0):
    """调整经纬度标注位置"""
    for label in gl.label_artists:
        if label.get_text().endswith(('E', 'W')):
            label.set_position((label.get_position()[0], label.get_position()[1] - lon_offset/72))
            label.set_rotation(0)
        elif label.get_text().endswith(('N', 'S')):
            label.set_position((label.get_position()[0] + lat_offset/72, label.get_position()[1]))
        label.set_fontsize(10)

# -------------------------- 8. 绘制2025年4月风速排位百分比地图 --------------------------
def plot_2025_april_wind_percent(ds_2025, save_dir='./wind_maps_2025_april/'):
    """绘制2025年4月10-13日风速排位百分比地图"""
    os.makedirs(save_dir, exist_ok=True)
    CHINA_LON_RANGE = [70, 140]
    CHINA_LAT_RANGE = [18, 55]
    proj = ccrs.AlbersEqualArea(central_longitude=105, central_latitude=35, standard_parallels=(25, 47))
    data_proj = ccrs.PlateCarree()

    # 颜色配置：0-100%完整范围，红色表示高百分比（高风速）
    bounds = np.arange(0, 101, 5)  # 0-100%，间隔5%
    cmap = plt.cm.RdBu_r  # 红-蓝反转，红色=高值，蓝色=低值
    norm = BoundaryNorm(bounds, cmap.N)

    for idx in range(len(ds_2025['time'])):
        time_val = ds_2025['time'].isel(time=idx).values
        date = pd.to_datetime(time_val)
        date_str = date.strftime('%Y-%m-%d')
        print(f"\n📌 绘制 {date_str} 风速排位百分比地图...")

        # 获取当天数据
        da = ds_2025['order_percent'].isel(time=idx)
        lon = da['lon'].values
        lat = da['lat'].values
        percent_data = da.values

        # 修正经纬度倒序
        if lon[0] > lon[-1]:
            lon = lon[::-1]
            percent_data = percent_data[:, ::-1] if len(percent_data.shape) > 1 else percent_data[::-1]
        if lat[0] > lat[-1]:
            lat = lat[::-1]
            percent_data = percent_data[::-1, :] if len(percent_data.shape) > 1 else percent_data[::-1]

        if len(percent_data.shape) == 2:
            # 网格化和插值
            lon_grid, lat_grid = np.meshgrid(lon, lat)
            lon_flat = lon_grid.ravel()
            lat_flat = lat_grid.ravel()
            percent_flat = percent_data.ravel()

            # 有效数据点
            valid_mask = ~np.isnan(percent_flat)
            if np.sum(valid_mask) == 0:
                print(f"[警告] {date_str} 无有效数据点，跳过绘图")
                continue
            lon_valid = lon_flat[valid_mask]
            lat_valid = lat_flat[valid_mask]
            percent_valid = percent_flat[valid_mask]
            print(f"[数据准备] 有效数据点：{len(lon_valid)} 个")

            # 高分辨率网格
            xi = np.linspace(CHINA_LON_RANGE[0], CHINA_LON_RANGE[1], 500)
            yi = np.linspace(CHINA_LAT_RANGE[0], CHINA_LAT_RANGE[1], 500)
            xi, yi = np.meshgrid(xi, yi)

            # 凸包掩码
            convex_hull_mask = create_convex_hull_mask(xi, yi, lon_valid, lat_valid)

            # 插值
            zi = griddata((lon_valid, lat_valid), percent_valid, (xi, yi), method='linear', fill_value=np.nan)

            # 修复异常值
            zi_fixed = fix_interpolation_outliers(zi, percent_valid, convex_hull_mask)

            # 中国掩码
            china_mask = create_china_mask_fast(xi, yi, downsample_factor=10)

            # 应用掩码
            zi_masked = zi_fixed.copy()
            zi_masked[~china_mask] = np.nan
            zi_masked = np.ma.masked_where(~china_mask, zi_masked)

        else:
            # 1D数据处理
            xi = lon
            yi = lat
            zi_masked = np.ma.masked_where((xi < 73) | (xi > 135) | (yi < 18) | (yi > 53), percent_data)

        # 绘图
        fig = plt.figure(figsize=(14, 10))
        ax = plt.axes(projection=proj)
        ax.set_extent(CHINA_LON_RANGE + CHINA_LAT_RANGE, crs=data_proj)

        # 填色图
        if len(zi_masked.shape) == 2:
            contourf = ax.contourf(xi, yi, zi_masked, 
                                  levels=bounds,
                                  cmap=cmap,
                                  norm=norm,
                                  transform=data_proj,
                                  alpha=1.0, 
                                  antialiased=True, 
                                  zorder=1)
        else:
            contourf = ax.scatter(xi[~zi_masked.mask], yi[~zi_masked.mask], 
                                 c=zi_masked[~zi_masked.mask],
                                 cmap=cmap, 
                                 norm=norm, 
                                 s=50, 
                                 alpha=0.8, 
                                 transform=data_proj, 
                                 zorder=1)

        # 边界线
        ax.add_feature(cfeature.NaturalEarthFeature(category='cultural', name='admin_0_countries',
                                                   scale='10m', facecolor='none', edgecolor='black', linewidth=1.5), zorder=10)
        try:
            ax.add_feature(cfeature.NaturalEarthFeature(category='cultural', name='admin_1_states_provinces',
                                                       scale='10m', facecolor='none', edgecolor='gray', linewidth=0.8), zorder=9)
        except:
            print(f"[边界警告] 加载省界失败")

        # 省会标注
        stroke_effect = withStroke(linewidth=3, foreground='white')
        for city, lon_c, lat_c in CAPITALS:
            if 70 <= lon_c <= 140 and 18 <= lat_c <= 55:
                ax.plot(lon_c, lat_c, 'ro', markersize=5, transform=data_proj, zorder=8)
                ax.text(lon_c + 0.3, lat_c + 0.3, city, fontsize=9, transform=data_proj,
                        color='black', path_effects=[stroke_effect], zorder=8)

        # 网格线
        gl = ax.gridlines(crs=data_proj, draw_labels=True, linewidth=0.8, color='gray', alpha=0.6, linestyle='--')
        gl.top_labels = False
        gl.right_labels = False
        gl.xformatter = LONGITUDE_FORMATTER
        gl.yformatter = LATITUDE_FORMATTER
        gl.xlabel_style = {'fontsize': 10}
        gl.ylabel_style = {'fontsize': 10}

        # 颜色条
        cbar = plt.colorbar(
            contourf, 
            ax=ax, 
            orientation='horizontal', 
            pad=0.08,          
            shrink=0.75,       
            aspect=50,         
            location='bottom',
            ticks=np.arange(0, 101, 10)
        )
        
        cbar.set_label(
            '1979-2025年风速排位百分比 (%)\n(红色: 高占比 = 该日风速在历史中排名靠前 | 蓝色: 低占比 = 排名靠后)',
            fontsize=12, 
            labelpad=8,
            y=0.5
        )
        cbar.ax.tick_params(labelsize=10)

        # 标题
        ax.set_title(
            f'中国区域日最大风速历史排位百分比 (1979-2025)\n{date_str}',
            fontsize=16, 
            fontweight='bold', 
            pad=20
        )

        # 保存图片
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        save_path = os.path.join(save_dir, f'china_wind_percent_2025_april_{date_str}_{timestamp}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # 清理当前绘图内存
        del zi, zi_fixed, zi_masked
        gc.collect()
        
        print(f"✅ 地图已保存：{save_path}")

# -------------------------- 主函数 --------------------------
if __name__ == "__main__":
    # 内存优化建议
    print("⚠️ 内存优化配置：")
    print(f"   - 数据降采样因子：{DOWNSAMPLE_FACTOR} (1=不降采样，2=降采样为1/2)")
    print(f"   - 分块计算大小：{CHUNK_SIZE}")
    print(f"   - 使用float32代替float64，内存占用减少50%")
    print("="*50)
    
    nc_file_path = r"E:\yy_reading\code\data\merge\merged_era5_wind.nc"
    try:
        print(f"🔍 当前xarray版本：{xr.__version__}")
        
        # 步骤1：读取并预处理数据
        ds = load_and_preprocess_nc(nc_file_path)
        
        # 步骤2：计算1979-2025年所有日最大风速
        ds_daily_max = calculate_all_daily_max_wind(ds)
        
        # 清理临时数据
        del ds
        import gc
        gc.collect()
        
        # 步骤3：计算全局排位和百分比
        ds_rank = calculate_global_rank_percent(ds_daily_max)
        
        # 步骤4：筛选2025年4月10-13日数据
        ds_2025_april = select_2025_april_data(ds_rank)
        
        # 清理大数组内存
        del ds_rank, ds_daily_max
        gc.collect()
        
        # 步骤5：绘制地图
        plot_2025_april_wind_percent(ds_2025_april)
        
        print("\n🎉 所有处理完成！地图保存在 ./wind_maps_2025_april/ 目录下")
    except Exception as e:
        print(f"\n❌ 处理出错：{e}")
        import traceback
        traceback.print_exc()