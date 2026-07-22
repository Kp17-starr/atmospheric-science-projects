import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from matplotlib.colors import BoundaryNorm
import warnings
import os
from shapely.ops import unary_union
from shapely.geometry import Point
import geopandas as gpd

# ===================== 全局配置 =====================
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False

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

# ===================== 【完美掩码函数】 =====================
def create_china_province_mask(lon_grid, lat_grid):
    """生成精确中国省区划掩码（包含台湾、海南、南海诸岛，完整领土）"""
    import geopandas as gpd
    from shapely.geometry import Point

    # 你的本地SHP文件
    shp_filename = './data/shp/cn_prov25.shp'
    gdf = gpd.read_file(shp_filename)

    # ===================== 【关键修复】包含所有岛屿，绝不丢失 =====================
    # 不做整体合并，而是保留**所有中国多边形（含岛屿）**
    all_china_geoms = gdf.geometry.tolist()  # 台湾、海南、所有岛都在里面

    # 展平经纬度
    lon_flat = lon_grid.flatten()
    lat_flat = lat_grid.flatten()
    mask_flat = np.zeros(lon_flat.shape, dtype=bool)

    # 逐点判断：只要在**任意一个中国区域内（含岛）**，就算有效
    for i in range(len(lon_flat)):
        point = Point(lon_flat[i], lat_flat[i])
        
        # 遍历所有中国多边形（大陆、台湾、海南、海岛全部判断）
        for geom in all_china_geoms:
            if geom.contains(point):
                mask_flat[i] = True
                break  # 找到就跳出，提速

    return mask_flat.reshape(lon_grid.shape)

# ===================== 计算阈值 =====================
def calculate_temporal_threshold_and_events(ds_daily_max, percentile=0.95):
    wind_da = ds_daily_max['wind_speed']
    threshold_da = wind_da.quantile(percentile, dim='time', skipna=True)
    is_event = wind_da >= threshold_da
    return xr.Dataset({
        'wind_threshold': threshold_da,
        'is_extreme_event': is_event,
        'actual_wind_speed': wind_da.where(is_event)
    })

# ===================== 保存 =====================
def save_events_to_netcdf(results_ds, save_path='results/wind_events.nc'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    encoding = {
        'is_extreme_event': {'dtype': 'i1', 'zlib': True},
        'wind_threshold': {'dtype': 'float32', 'zlib': True},
        'actual_wind_speed': {'dtype': 'float32', 'zlib': True}
    }
    results_ds.to_netcdf(save_path, encoding=encoding)
    print("✅ 保存完成：", save_path)

# ===================== 【绘图：绝对安全、不破坏数据】 =====================
def plot_wind_threshold_map(da, save_dir='./MaxWindfrequency/'):
    os.makedirs(save_dir, exist_ok=True)
    CHINA_LON_RANGE = [70, 140]
    CHINA_LAT_RANGE = [15, 60]
    proj = ccrs.PlateCarree()

    lon = da.lon.values
    lat = da.lat.values
    data = da.values.copy()  # ✅ 复制，绝不改原始数据

    # 修正经纬度顺序
    if lon[0] > lon[-1]:
        lon = lon[::-1]
        data = data[:, ::-1]
    if lat[0] > lat[-1]:
        lat = lat[::-1]
        data = data[::-1, :]

    # ✅ 生成二维网格（关键！不传错参就不会报错）
    lon_grid, lat_grid = np.meshgrid(lon, lat)

    # ✅ 正确调用掩码（二维网格传入）
    china_mask = create_china_province_mask(lon_grid, lat_grid)

    # ✅ 绘图用数据：中国以外设为nan，不影响原始数据
    plot_data = np.where(china_mask, data, np.nan)

    # 自动颜色区间
    vmin = np.nanmin(plot_data)
    vmax = np.nanmax(plot_data)
    #bounds = np.linspace(vmin, vmax, 12)
    bounds = [8.5,10,11.5,13,14.5,15,16.5,18,19.5,21,22.5,24,25.5,27]
    norm = BoundaryNorm(bounds, plt.cm.YlOrRd.N)

    fig = plt.figure(figsize=(14, 10))
    ax = plt.axes(projection=proj)
    ax.set_extent(CHINA_LON_RANGE + CHINA_LAT_RANGE, crs=proj)

    cf = ax.contourf(lon_grid, lat_grid, plot_data,
                     levels=bounds, cmap='YlOrRd', norm=norm, transform=proj)
    # 城市
    for name, lo, la in CAPITALS:
        ax.plot(lo, la, 'k.', markersize=4, transform=proj)
        ax.text(lo + 0.3, la + 0.15, name, fontsize=9, transform=proj)
    # 绘制边界（优先读取本地shp，兼容原有逻辑）
    china_shp_path=r'./data/shp/bou1_4l.shp'
    prov_shp_path='./data/shp/cn_prov25.shp'
    china_gdf = gpd.read_file(china_shp_path)
    prov_gdf = gpd.read_file(prov_shp_path)
    # 省界（灰色）
    prov_gdf.plot(
        ax=ax, facecolor='none', edgecolor='gray', linewidth=1,
        transform=proj, zorder=9
    )
    # 国界（红色）
    china_gdf.plot(
        ax=ax, facecolor='none', edgecolor='red', linewidth=1.5,
        transform=proj, zorder=10
    )
    

    

    # 网格
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, linestyle='--')
    gl.top_labels = gl.right_labels = False
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    plt.title('Extreme Wind Speed Threshold (5% top)', fontsize=16)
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
    ax_nanhai.set_extent([105, 125, 0, 25], crs=proj)
    ax_nanhai.contourf(
        lon_grid, lat_grid, plot_data,
        levels=bounds, cmap='YlOrRd', norm=norm,
        transform=proj, alpha=1.0, antialiased=True, zorder=1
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
                transform=proj, zorder=9
            )
        china_gdf.plot(
                ax=ax_nanhai, facecolor='none', edgecolor='red', linewidth=1.5,
                transform=proj, zorder=10
            )
    except:
        pass
    ax_nanhai.set_title("South China Sea Islands", fontsize=10)
    sparse_ticks = [8.5,10,11.5,13,14.5,15,16.5,18,19.5,21,22.5,24,25.5,27]
    cbar = plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.07, shrink=0.75, ticks=sparse_ticks)
    cbar.set_label('Wind Threshold (m/s)', fontsize=12)

    
    plt.savefig(os.path.join(save_dir, 'wind_threshold.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ 绘图完成：中国版图 + 颜色正常 + 数据安全！")

# ===================== 主程序 =====================
if __name__ == "__main__":
    ds = xr.open_dataset("dailyMax.nc")
    res = calculate_temporal_threshold_and_events(ds, 0.95)
    save_events_to_netcdf(res)
    plot_wind_threshold_map(res['wind_threshold'])
    print("\n🎉 全部成功完成！")