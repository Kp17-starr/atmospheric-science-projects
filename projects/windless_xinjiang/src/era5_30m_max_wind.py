# 尝试导入必要的库
print("正在导入必要的库...")
try:
    import numpy as np
    import matplotlib.pyplot as plt
    print("numpy和matplotlib导入成功")
except ImportError as e:
    print(f"导入numpy或matplotlib失败: {e}")

try:
    import xarray as xr
    print("xarray导入成功")
except ImportError:
    print("xarray未安装，尝试使用netCDF4和numpy替代")
    try:
        from netCDF4 import Dataset
        use_netcdf4 = True
    except ImportError:
        print("netCDF4也未安装，无法读取NC文件")
        raise

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
    print("cartopy导入成功")
except ImportError:
    print("cartopy未安装，将使用基础绘图")
    use_cartopy = False
else:
    use_cartopy = True

try:
    from cnmaps import get_adm_maps, draw_maps, clip_contours_by_map
    print("cnmaps导入成功")
except ImportError:
    print("cnmaps未安装，将不进行地图裁剪")
    use_cnmaps = False
else:
    use_cnmaps = True

from matplotlib.ticker import MaxNLocator
import os
from datetime import datetime

def calculate_30m_wind(u10, v10):
    """
    从10米风速计算30米风速
    使用幂律风廓线公式: V30 = V10 * (30/10)^α
    其中α为风廓线指数，中性条件下通常取0.14
    """
    alpha = 0.14  # 风廓线指数
    u30 = u10 * (30/10) ** alpha
    v30 = v10 * (30/10) ** alpha
    return u30, v30

def process_yearly_max_wind(year, file_path, output_dir):
    """
    处理一年的风速数据，计算30米高度的极大风速并保存结果
    """
    print(f"处理{year}年数据...")
    
    # 读取数据
    try:
        if 'use_netcdf4' in globals() and use_netcdf4:
            # 使用netCDF4读取
            nc = Dataset(file_path, 'r')
            # 尝试获取常用的经纬度和风速变量名
            if 'latitude' in nc.variables:
                lats = nc.variables['latitude'][:]
                lons = nc.variables['longitude'][:]
            elif 'lat' in nc.variables:
                lats = nc.variables['lat'][:]
                lons = nc.variables['lon'][:]
            else:
                print("无法找到经纬度变量")
                return None
            
            # 尝试获取u和v分量
            if 'u10' in nc.variables and 'v10' in nc.variables:
                u10 = nc.variables['u10'][:]
                v10 = nc.variables['v10'][:]
            elif 'u' in nc.variables and 'v' in nc.variables:
                u10 = nc.variables['u'][:]
                v10 = nc.variables['v'][:]
            else:
                print("无法找到风速分量变量")
                return None
            nc.close()
        else:
            # 使用xarray读取
            ds = xr.open_dataset(file_path)
            
            # 获取经纬度
            if 'latitude' in ds.coords:
                lats = ds['latitude'].data
                lons = ds['longitude'].data
            elif 'lat' in ds.coords:
                lats = ds['lat'].data
                lons = ds['lon'].data
            else:
                print("无法找到经纬度变量")
                return None
            
            # 获取10米风速数据
            if 'u10' in ds and 'v10' in ds:
                u10 = ds['u10'].data
                v10 = ds['v10'].data
            elif 'u' in ds and 'v' in ds:
                u10 = ds['u'].data
                v10 = ds['v'].data
            else:
                # 尝试查找其他可能的变量名
                print("可用变量:", list(ds.variables.keys()))
                return None
    except Exception as e:
        print(f"读取文件失败: {e}")
        return None
    
    # 计算30米风速
    u30, v30 = calculate_30m_wind(u10, v10)
    
    # 计算风速大小
    wind_speed_30m = np.sqrt(u30**2 + v30**2)
    
    # 计算年极大风速（时间维度上的最大值）
    max_wind_speed_30m = np.max(wind_speed_30m, axis=0)
    
    # 创建结果字典
    result = {
        'lat': lats,
        'lon': lons,
        'max_wind_speed_30m': max_wind_speed_30m
    }
    
    # 尝试保存结果
    try:
        if 'use_netcdf4' in globals() and use_netcdf4:
            # 使用netCDF4保存
            output_file = os.path.join(output_dir, f"max_wind_30m_{year}.nc")
            nc_out = Dataset(output_file, 'w')
            
            # 创建维度
            nc_out.createDimension('lat', len(lats))
            nc_out.createDimension('lon', len(lons))
            
            # 创建变量
            lat_var = nc_out.createVariable('lat', 'f4', ('lat',))
            lon_var = nc_out.createVariable('lon', 'f4', ('lon',))
            max_wind_var = nc_out.createVariable('max_wind_speed_30m', 'f4', ('lat', 'lon',))
            
            # 设置属性
            nc_out.description = f'{year}年年极大风速（30米高度）'
            nc_out.unit = 'm/s'
            nc_out.calculation_method = '使用幂律风廓线公式从10米风速计算30米风速，然后取年最大值'
            lat_var.units = 'degrees_north'
            lon_var.units = 'degrees_east'
            max_wind_var.units = 'm/s'
            max_wind_var.description = '30米高度年极大风速'
            
            # 写入数据
            lat_var[:] = lats
            lon_var[:] = lons
            max_wind_var[:] = max_wind_speed_30m
            
            nc_out.close()
            print(f"结果已保存至: {output_file}")
        elif 'xr' in globals():
            # 使用xarray保存
            ds_max_wind = xr.Dataset(
                data_vars={
                    'max_wind_speed_30m': (['lat', 'lon'], max_wind_speed_30m)
                },
                coords={
                    'lon': lons,
                    'lat': lats
                },
                attrs={
                    'description': f'{year}年年极大风速（30米高度）',
                    'unit': 'm/s',
                    'calculation_method': '使用幂律风廓线公式从10米风速计算30米风速，然后取年最大值'
                }
            )
            output_file = os.path.join(output_dir, f"max_wind_30m_{year}.nc")
            ds_max_wind.to_netcdf(output_file)
            print(f"结果已保存至: {output_file}")
    except Exception as e:
        print(f"保存结果文件失败: {e}")
    
    return result

def plot_max_wind(result, year, output_dir):
    """
    绘制极大风速分布图
    """
    lats = result['lat']
    lons = result['lon']
    max_wind = result['max_wind_speed_30m']
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体为黑体
    plt.rcParams['axes.unicode_minus'] = False  # 解决保存图像时负号'-'显示为方块的问题
    
    # 创建图形
    fig = plt.figure(figsize=(12, 10), dpi=300)
    
    if use_cartopy:
        proj = ccrs.PlateCarree()
        region = [74, 96, 34, 51]  # 新疆区域范围
        ax = plt.axes(projection=proj)
        ax.set_extent(region, crs=proj)
        
        # 添加地图特征
        ax.add_feature(cfeature.BORDERS, linewidth=0.8, edgecolor='black')
        ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    else:
        ax = plt.axes()
    
    # 绘制等高线填色图
    levels = np.linspace(0, np.max(max_wind), 20)
    if use_cartopy:
        con = ax.contourf(lons, lats, max_wind, levels=levels, cmap='RdYlBu_r', extend='both', transform=ccrs.PlateCarree())
    else:
        con = ax.contourf(lons, lats, max_wind, levels=levels, cmap='RdYlBu_r', extend='both')
    
    # 尝试裁剪到新疆区域
    if use_cnmaps and use_cartopy:
        try:
            map_polygon = get_adm_maps(province='新疆维吾尔自治区', record='first', only_polygon=True)
            clip_contours_by_map(con, map_polygon)
            draw_maps(map_polygon, linewidth=1.2, color='black')
        except Exception as e:
            print(f"地图裁剪失败: {e}")
    
    # 设置刻度
    if use_cartopy:
        ax.set_xticks([75, 80, 85, 90, 95], crs=ccrs.PlateCarree())
        ax.set_yticks([35, 40, 45, 50], crs=ccrs.PlateCarree())
        ax.xaxis.set_major_formatter(LongitudeFormatter())
        ax.yaxis.set_major_formatter(LatitudeFormatter())
    else:
        ax.set_xticks([75, 80, 85, 90, 95])
        ax.set_yticks([35, 40, 45, 50])
        ax.set_xlabel('经度')
        ax.set_ylabel('纬度')
    
    ax.tick_params(axis='x', top=True, which='major', direction='in', length=8, width=1.5, labelsize=12, pad=10)
    ax.tick_params(axis='y', right=True, which='major', direction='in', length=8, width=1.5, labelsize=12, pad=10)
    
    # 添加颜色条
    cbar = plt.colorbar(con, ax=ax, orientation='vertical', pad=0.05, shrink=0.8)
    cbar.set_label('极大风速（m/s）', fontsize=14)
    cbar.ax.tick_params(labelsize=12)
    
    # 添加标题
    plt.suptitle(f'{year}年新疆地区30米高度极大风速分布图', fontsize=18, y=0.97)
    
    # 保存图片
    output_file = os.path.join(output_dir, f"{year}年新疆30米极大风速分布图.jpg")
    plt.savefig(output_file, bbox_inches='tight')
    print(f"图像已保存至: {output_file}")
    
    plt.close()

def batch_process_years(years, base_dir, output_dir):
    """
    批量处理多年数据
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 处理每年数据
    for year in years:
        # 查找该年份的NC文件
        year_files = []
        for root, dirs, files in os.walk(base_dir):
            for file in files:
                if str(year) in file and file.endswith('.nc'):
                    year_files.append(os.path.join(root, file))
        
        if not year_files:
            print(f"警告: {year}年的NC文件未找到")
            continue
        
        print(f"找到{year}年的文件: {len(year_files)}个")
        for file_path in year_files:
            print(f"处理文件: {file_path}")
            # 创建临时数据集用于存储结果
            result = process_yearly_max_wind(year, file_path, output_dir)
            if result:
                # 这里result是一个字典，包含经纬度和极大风速数据
                plot_max_wind(result, year, output_dir)
                break  # 处理第一个有效文件后跳出循环

if __name__ == "__main__":
    # 设置参数
    years = [2023]  # 可以设置为需要处理的年份列表
    base_dir = "e:\\yy_reading"
    output_dir = os.path.join(base_dir, "max_wind_results")
    
    # 运行批处理
    print(f"开始处理{years}年的ERA5风速数据...")
    batch_process_years(years, base_dir, output_dir)
    print("处理完成！")