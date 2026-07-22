#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
检查北京地区风速数据脚本
用于验证era5_10m_wind_2025_02-04.nc文件中北京地区的风速数据
"""

import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from datetime import datetime

# 北京地区经纬度范围
BEIJING_LON_MIN = 115.4167  # 东经 115°25′
BEIJING_LON_MAX = 117.5     # 东经 117°30′
BEIJING_LAT_MIN = 39.4333   # 北纬 39°26′
BEIJING_LAT_MAX = 41.05     # 北纬 41°03′

# 数据文件路径
data_dir = os.path.join(os.path.dirname(__file__), 'data')
nc_file = os.path.join(data_dir, 'era5_10m_wind_2025_02-04.nc')

print(f"开始检查北京地区风速数据")
print(f"数据文件: {nc_file}")

# 检查文件是否存在
if not os.path.exists(nc_file):
    print(f"错误: 找不到数据文件 {nc_file}")
    exit(1)

# 打开NetCDF文件
print(f"正在读取NetCDF文件...")
try:
    ds = xr.open_dataset(nc_file)
    print(f"文件读取成功")
    print(f"数据集信息:")
    print(f"  变量: {list(ds.variables)}")
    print(f"  维度: {list(ds.dims)}")
    print(f"  时间范围: {ds.valid_time[0].values} 到 {ds.valid_time[-1].values}")
    
    # 获取经纬度信息
    lons = ds.longitude.values
    lats = ds.latitude.values
    print(f"  经度范围: {lons.min()} 到 {lons.max()}")
    print(f"  纬度范围: {lats.min()} 到 {lats.max()}")
    
    # 找到北京地区的索引
    lon_mask = (lons >= BEIJING_LON_MIN) & (lons <= BEIJING_LON_MAX)
    lat_mask = (lats >= BEIJING_LAT_MIN) & (lats <= BEIJING_LAT_MAX)
    
    beijing_lons = lons[lon_mask]
    beijing_lats = lats[lat_mask]
    
    print(f"北京地区网格点数量: {len(beijing_lons)} x {len(beijing_lats)} = {len(beijing_lons) * len(beijing_lats)}")
    print(f"北京地区经度点: {beijing_lons}")
    print(f"北京地区纬度点: {beijing_lats}")
    
    # 提取北京地区的风速数据
    # 假设变量名为u10和v10（ERA5 10米风速的标准变量名）
    if 'u10' in ds.variables and 'v10' in ds.variables:
        print("\n开始提取北京地区风速数据...")
        
        # 提取北京地区的风速数据
        # 使用where方法和条件来选择北京地区的数据
        beijing_u_wind = ds.u10.where(
            (ds.longitude >= BEIJING_LON_MIN) & 
            (ds.longitude <= BEIJING_LON_MAX) & 
            (ds.latitude >= BEIJING_LAT_MIN) & 
            (ds.latitude <= BEIJING_LAT_MAX), 
            drop=True
        )
        beijing_v_wind = ds.v10.where(
            (ds.longitude >= BEIJING_LON_MIN) & 
            (ds.longitude <= BEIJING_LON_MAX) & 
            (ds.latitude >= BEIJING_LAT_MIN) & 
            (ds.latitude <= BEIJING_LAT_MAX), 
            drop=True
        )
        
        # 转换为numpy数组
        u_wind = beijing_u_wind.values
        v_wind = beijing_v_wind.values
        wind_speed = np.sqrt(u_wind**2 + v_wind**2)
        
        # 更新经纬度信息
        beijing_lons = beijing_u_wind.longitude.values
        beijing_lats = beijing_u_wind.latitude.values
        print(f"北京地区实际网格点数量: {len(beijing_lons)} x {len(beijing_lats)} = {len(beijing_lons) * len(beijing_lats)}")
        
        # 获取时间信息
        times = ds.valid_time.values
        
        # 按月分析数据
        months = np.array([datetime.utcfromtimestamp(time.astype('datetime64[s]').astype('int64')).month for time in times])
        
        # 分析2月数据
        february_mask = months == 2
        if np.any(february_mask):
            feb_max_speed = wind_speed[february_mask].max()
            feb_max_time_idx = np.unravel_index(wind_speed[february_mask].argmax(), wind_speed[february_mask].shape)
            feb_time_idx = np.where(february_mask)[0][feb_max_time_idx[0]]
            feb_max_lat_idx = feb_max_time_idx[1]
            feb_max_lon_idx = feb_max_time_idx[2]
            
            print(f"\n2月北京地区风速统计:")
            print(f"  最大风速: {feb_max_speed:.2f} m/s")
            print(f"  最大风速位置: 经度={beijing_lons[feb_max_lon_idx]:.4f}, 纬度={beijing_lats[feb_max_lat_idx]:.4f}")
            print(f"  最大风速时间: {times[feb_time_idx]}")
            print(f"  平均风速: {wind_speed[february_mask].mean():.2f} m/s")
        
        # 分析3月数据
        march_mask = months == 3
        if np.any(march_mask):
            mar_max_speed = wind_speed[march_mask].max()
            mar_max_time_idx = np.unravel_index(wind_speed[march_mask].argmax(), wind_speed[march_mask].shape)
            mar_time_idx = np.where(march_mask)[0][mar_max_time_idx[0]]
            mar_max_lat_idx = mar_max_time_idx[1]
            mar_max_lon_idx = mar_max_time_idx[2]
            
            print(f"\n3月北京地区风速统计:")
            print(f"  最大风速: {mar_max_speed:.2f} m/s")
            print(f"  最大风速位置: 经度={beijing_lons[mar_max_lon_idx]:.4f}, 纬度={beijing_lats[mar_max_lat_idx]:.4f}")
            print(f"  最大风速时间: {times[mar_time_idx]}")
            print(f"  平均风速: {wind_speed[march_mask].mean():.2f} m/s")
        
        # 重点分析4月数据
        april_mask = months == 4
        if np.any(april_mask):
            apr_max_speed = wind_speed[april_mask].max()
            apr_max_time_idx = np.unravel_index(wind_speed[april_mask].argmax(), wind_speed[april_mask].shape)
            apr_time_idx = np.where(april_mask)[0][apr_max_time_idx[0]]
            apr_max_lat_idx = apr_max_time_idx[1]
            apr_max_lon_idx = apr_max_time_idx[2]
            
            print(f"\n4月北京地区风速统计:")
            print(f"  最大风速: {apr_max_speed:.2f} m/s")
            print(f"  最大风速位置: 经度={beijing_lons[apr_max_lon_idx]:.4f}, 纬度={beijing_lats[apr_max_lat_idx]:.4f}")
            print(f"  最大风速时间: {times[apr_time_idx]}")
            print(f"  平均风速: {wind_speed[april_mask].mean():.2f} m/s")
            
            # 检查是否存在超过30m/s的风速
            high_speed_mask = wind_speed[april_mask] >= 30
            if np.any(high_speed_mask):
                print(f"\n4月北京地区存在高速风速 (>30m/s) 的情况:")
                # 找出所有超过30m/s的风速值
                high_speed_indices = np.argwhere(wind_speed[april_mask] >= 30)
                print(f"  高速风速出现次数: {len(high_speed_indices)}")
                if len(high_speed_indices) > 0:
                    high_speed_values = [wind_speed[april_mask][idx[0], idx[1], idx[2]] for idx in high_speed_indices]
                    print(f"  最高风速: {max(high_speed_values):.2f} m/s")
                    # 打印前5个高速风速的位置和时间
                    for i, idx in enumerate(high_speed_indices[:5]):
                        time_idx = np.where(april_mask)[0][idx[0]]
                        lon = beijing_lons[idx[2]]
                        lat = beijing_lats[idx[1]]
                        speed = wind_speed[april_mask][idx[0], idx[1], idx[2]]
                        print(f"  第{i+1}个高速点: {speed:.2f} m/s, 经度={lon:.4f}, 纬度={lat:.4f}, 时间={times[time_idx]}")
            else:
                print(f"\n4月北京地区没有超过30m/s的风速")
        
        # 检查整个时期的最大风速
        overall_max_speed = wind_speed.max()
        overall_max_idx = np.unravel_index(wind_speed.argmax(), wind_speed.shape)
        overall_max_time = times[overall_max_idx[0]]
        overall_max_lat = beijing_lats[overall_max_idx[1]]
        overall_max_lon = beijing_lons[overall_max_idx[2]]
        
        print(f"\n整个时期(2-4月)北京地区风速统计:")
        print(f"  最大风速: {overall_max_speed:.2f} m/s")
        print(f"  最大风速位置: 经度={overall_max_lon:.4f}, 纬度={overall_max_lat:.4f}")
        print(f"  最大风速时间: {overall_max_time}")
        print(f"  平均风速: {wind_speed.mean():.2f} m/s")
        
        # 查找是否存在接近或超过37m/s的风速
        if overall_max_speed >= 35:
            print(f"\n警告: 发现接近37m/s的风速值: {overall_max_speed:.2f} m/s")
        elif overall_max_speed >= 30:
            print(f"\n发现超过30m/s的风速值: {overall_max_speed:.2f} m/s")
        else:
            print(f"\n北京地区最大风速未超过30m/s")
        
        # 分析可视化代码中颜色映射的截断问题
        print(f"\n关于可视化截断问题的分析:")
        print(f"1. polar_wind_visualization.py中设置了颜色映射范围为0-30 m/s (vmin=0, vmax=30)")
        print(f"2. 这意味着任何超过30m/s的值在可视化时都会被截断到30m/s")
        print(f"3. 如果北京地区存在37m/s的风速，它会在图中显示为30m/s")
        
        if overall_max_speed > 30:
            print(f"4. 数据中确实存在超过30m/s的风速: {overall_max_speed:.2f} m/s")
            print(f"   但由于颜色映射限制，这些高速区域在图中不会显示出实际数值")
        
        # 检查数据中是否存在异常值
        print(f"\n异常值检测:")
        # 计算风速的统计信息
        wind_flat = wind_speed.flatten()
        q1 = np.percentile(wind_flat, 25)
        q3 = np.percentile(wind_flat, 75)
        iqr = q3 - q1
        upper_bound = q3 + 1.5 * iqr
        
        outliers = wind_flat[wind_flat > upper_bound]
        print(f"  IQR方法检测到的异常值数量: {len(outliers)}")
        if len(outliers) > 0:
            print(f"  最大异常值: {outliers.max():.2f} m/s")
        
    else:
        print(f"错误: 在数据集{nc_file}中未找到u10和v10变量")
        print(f"可用变量: {list(ds.variables)}")
        
    # 关闭数据集
    ds.close()
    
    # 关于绿色圆点的分析
    print(f"\n关于图中绿色圆点的分析:")
    print(f"1. 从polar_wind_visualization.py代码分析:")
    print(f"   - 城市标记使用的是红色圆点 ('ro', 第136行)")
    print(f"   - 散点图使用的是viridis色带，根据风速值着色 (第141-142行)")
    print(f"   - viridis色带从深蓝色(低值)渐变到黄色(中值)再到深绿色(高值)")
    print(f"2. 绿色圆点可能是:")
    print(f"   - 风速较高的地区(由于使用viridis色带，高风速值会显示为绿色)")
    print(f"   - 当主图绘制失败时，备用方案中的散点图(第370-378行)")
    print(f"3. 由于颜色映射范围设置为0-30 m/s，即使存在更高的风速，也会在相同的色带范围内显示")
    
    print(f"\n分析完成!")
    
except Exception as e:
    print(f"读取NetCDF文件时出错: {str(e)}")
    import traceback
    traceback.print_exc()
