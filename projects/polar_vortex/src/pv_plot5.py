import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np
import os
'''
import matplotlib as mpl

# 设置全局字体，支持中文
mpl.rcParams["font.family"] = ["SimHei","simsun"]
# 解决负号显示问题（可选）
mpl.rcParams["axes.unicode_minus"] = False  # 正确显示负号
'''

# 后续绘图代码中，中文标题、标签等会自动使用指定字体
# =====================================================
# 文件路径设置
# =====================================================
datadir = "D:/NCL/cygwin/home/17443/mars/bin/"
height_file = "era5_geopotential_height_anomaly_2025_02_04.nc"
pv_file = "era5_pv_2025_02-04.nc"  # 修正文件名拼写错误

height_path = os.path.join(datadir, height_file)
pv_path = os.path.join(datadir, pv_file)

print(f"使用数据目录: {datadir}")
print(f"位势高度文件: {height_path}")
print(f"位涡文件: {pv_path}")
# 1. 读取数据（假设为NetCDF格式）
data = xr.open_dataset(pv_path)
target_time = '2025-04-10T00:00:00'  # 目标时间点
pressure_levels = [100, 300, 500, 700, 1000]  # 5个压力层级
# 转换经度坐标：0~360 -> -180~180
def convert_lon_360_to_180(ds, lon_dim='longitude'):
    """将0~360度的经度坐标转换为-180~180度"""
    # 复制数据集
    ds = ds.copy()
    
    # 获取经度坐标
    lon = ds[lon_dim]
    
    # 创建新的经度坐标
    new_lon = np.where(lon > 180, lon - 360, lon)
    
    # 对数据进行滚动，使经度从小到大排列
    roll_amount = int(len(lon) / 2)
    ds = ds.roll({lon_dim: roll_amount}, roll_coords=True)
    
    # 重新分配新的经度坐标
    ds = ds.assign_coords({lon_dim: new_lon})
    
    # 对经度进行排序
    ds = ds.sortby(lon_dim)
    
    return ds

# 应用转换
#data = convert_lon_360_to_180(ds)
'''
# 2. 设置极地投影（北极为例）
proj = ccrs.NorthPolarStereo()  # 北极投影
#data_crs = ccrs.PlateCarree()   # 原始数据为经纬度坐标
extent = [-180, 180, 60, 90]  # 北极区域范围
data_crs = ccrs.PlateCarree()  # 数据原始坐标系
# 3. 定义等高线参数
contour_levels = np.arange(0, 12, 2)  # 等值线间隔：0,2,4,...,10 PVU
highlight_level = 2  # 重点标注2PVU线（对流层顶特征）
'''
# 2. 定义优化后的极地投影参数
projection = ccrs.NorthPolarStereo(
    central_longitude=0,  # 中心经线（对准涡旋中心，可尝试 90°W 等）
    true_scale_latitude=70  # 标准纬线（控制变形，70°N 突出极区）
)
#projection=ccrs.PlateCarree()
extent = [-180, 180, 40, 90]  # 北极区域范围
#data_crs=ccrs.NorthPolarStereo()
data_crs = ccrs.PlateCarree()  # 数据原始坐标系


# 4. 循环绘制5个压力层级的等高线图
for level in pressure_levels:
    # 提取数据
    pv = data.sel(valid_time=target_time, pressure_level=level)['pv']
    pv=pv*10**6
    
   
    
    #pv = data.sel(valid_time=target_time, pressure_level=level)['pv']

    lon = pv.longitude
    
    lat = pv.latitude
    
    # 创建画布
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={'projection': projection})
    # 设置地图范围
    ax.set_extent(extent, crs=data_crs)

    # 5. 绘制填色图+等高线
    # 5.1 填色图（突出环状分布）
    #levels = np.logspace(np.log10(0.1), np.log10(50), 20),
    if level==100:
        level_space=np.arange(0, 30, 1)  # 更细的间隔（0-10 PVU，步长1）
    else:
        level_space=np.arange(0, 10, 1)  # 更细的间隔（0-10 PVU，步长1）

    filled = ax.contourf(
    lon, lat, pv,    
    levels=level_space,    
    cmap='coolwarm',
    transform=ccrs.PlateCarree(),
    alpha=0.8  # 填充色透明度
    )
    '''
   
   
    # 绘制填充等高线（区分数值区间）
    filled = ax.contourf(
        lon, lat, pv,
        levels=contour_levels,
        transform=data_crs,
        cmap='coolwarm',  # 蓝-红渐变
        alpha=0.8  # 填充色透明度
    )

    
    # 绘制等值线（黑色线条）
    contours = ax.contour(
        lon, lat, pv,
        levels=contour_levels,
        transform=data_crs,
        colors='black',
        linewidths=1
    )
    
    # 重点标注2PVU线（加粗+标签）
    ax.contour(
        lon, lat, pv,
        levels=[highlight_level],
        transform=data_crs,
        colors='black',
        linewidths=1,
        linestyles='-'
    )
    
    # 添加等值线标签
    ax.clabel(contours, inline=True, fontsize=8, fmt='%d')
    '''
    # 添加地理特征
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, color='gray')  # 海岸线
    ax.add_feature(cfeature.LAND, color='lightgray', alpha=0.3)     # 陆地阴影
    ax.gridlines(
        draw_labels=True,  # 标注经纬线
        linewidth=0.5,
        color='gray',
        linestyle='--'
    )
    
    # 设置标题和色标 
    plt.title(f'contours of potential vorticity({level}hPa)\ntime:{target_time}', fontsize=12)
    cbar = plt.colorbar(filled, ax=ax, orientation='horizontal', pad=0.05)
    cbar.set_label('potential vorticity(PVU)', fontsize=10)
    
    # 保存图像
    plt.savefig(f'pv_contour_{level}hPa.png', dpi=300, bbox_inches='tight')
    plt.close()