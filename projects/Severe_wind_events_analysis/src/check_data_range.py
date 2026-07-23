#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
检查ERA5数据范围脚本
验证下载的数据是否包含特定日期范围（2025年4月11-14日）
"""

import os
import numpy as np
import xarray as xr
from datetime import datetime, timedelta

# 北京地区经纬度范围
BEIJING_LON_MIN = 115.4167  # 东经 115°25′
BEIJING_LON_MAX = 117.5     # 东经 117°30′
BEIJING_LAT_MIN = 39.4333   # 北纬 39°26′
BEIJING_LAT_MAX = 41.05     # 北纬 41°03′

# 特别关注的日期范围
TARGET_START_DATE = datetime(2025, 4, 11)
TARGET_END_DATE = datetime(2025, 4, 14)

# 数据文件路径
data_dir = os.path.join(os.path.dirname(__file__), 'data')
nc_file = os.path.join(data_dir, 'era5_10m_wind_2025_02-04.nc')

print(f"开始检查ERA5数据范围")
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
    
    # 检查时间维度
    if 'valid_time' in ds.dims:
        print(f"\n时间维度分析:")
        times = ds.valid_time.values
        
        # 转换为datetime对象以便比较
        dt_times = np.array([datetime.utcfromtimestamp(time.astype('datetime64[s]').astype('int64')) for time in times])
        
        start_time = dt_times[0]
        end_time = dt_times[-1]
        
        print(f"  数据时间范围: {start_time} 到 {end_time}")
        print(f"  总时间点数: {len(times)}")
        print(f"  时间间隔: {(dt_times[1] - dt_times[0]).total_seconds() / 3600} 小时")
        
        # 检查目标日期范围是否在数据中
        target_times_mask = (dt_times >= TARGET_START_DATE) & (dt_times <= TARGET_END_DATE)
        target_times = dt_times[target_times_mask]
        
        print(f"\n检查特定日期范围 ({TARGET_START_DATE} 到 {TARGET_END_DATE}):")
        if len(target_times) > 0:
            print(f"  ✓ 目标日期范围数据存在")
            print(f"  目标范围内时间点数: {len(target_times)}")
            print(f"  第一个时间点: {target_times[0]}")
            print(f"  最后一个时间点: {target_times[-1]}")
            
            # 检查时间点是否完整（每小时一个）
            expected_hours = (TARGET_END_DATE - TARGET_START_DATE).days * 24 + 25  # +25 因为包含起止时间
            actual_hours = len(target_times)
            print(f"  期望时间点数: {expected_hours}")
            print(f"  实际时间点数: {actual_hours}")
            
            if actual_hours == expected_hours:
                print(f"  ✓ 目标日期范围内数据完整")
            else:
                print(f"  ⚠️  目标日期范围内数据不完整，缺少 {expected_hours - actual_hours} 个时间点")
                
                # 找出缺失的时间点
                expected_times = []
                current = TARGET_START_DATE
                while current <= TARGET_END_DATE:
                    expected_times.append(current)
                    current += timedelta(hours=1)
                
                # 转换为numpy数组以便比较
                expected_times_np = np.array(expected_times)
                
                # 找出缺失的时间点
                missing_times = [t for t in expected_times_np if t not in target_times]
                
                if len(missing_times) > 0:
                    print(f"  缺失的时间点数: {len(missing_times)}")
                    print(f"  前5个缺失的时间点:")
                    for i, t in enumerate(missing_times[:5]):
                        print(f"    {t}")
        else:
            print(f"  ❌ 目标日期范围数据不存在")
            print(f"  数据时间范围: {start_time} 到 {end_time}")
            
        # 分析数据的连续性
        print(f"\n数据连续性分析:")
        gaps = []
        for i in range(1, len(dt_times)):
            diff_hours = (dt_times[i] - dt_times[i-1]).total_seconds() / 3600
            if diff_hours > 1.01:  # 允许微小的浮点误差
                gaps.append((dt_times[i-1], dt_times[i], diff_hours))
        
        if len(gaps) > 0:
            print(f"  ⚠️  发现 {len(gaps)} 个数据间隔大于1小时的地方:")
            for i, (prev, curr, hours) in enumerate(gaps[:10]):
                print(f"    间隔 {i+1}: {prev} -> {curr}, 间隔 {hours:.2f} 小时")
            if len(gaps) > 10:
                print(f"    ... 还有 {len(gaps) - 10} 个间隔未显示")
        else:
            print(f"  ✓ 数据在时间上是连续的（每小时一个数据点）")
    
    # 提取北京地区在目标日期范围内的数据
    if 'valid_time' in ds.dims and len(target_times) > 0:
        print(f"\n提取北京地区目标日期范围的风速数据...")
        
        # 获取目标日期范围的索引
        target_indices = np.where(target_times_mask)[0]
        
        # 提取北京地区的数据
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
        
        # 计算风速大小
        u_wind = beijing_u_wind.values
        v_wind = beijing_v_wind.values
        wind_speed = np.sqrt(u_wind**2 + v_wind**2)
        
        # 分析目标日期范围内的风速
        target_wind_speed = wind_speed[target_indices]
        
        print(f"北京地区目标日期范围内风速统计:")
        print(f"  最大风速: {target_wind_speed.max():.2f} m/s")
        print(f"  平均风速: {target_wind_speed.mean():.2f} m/s")
        print(f"  风速范围: {target_wind_speed.min():.2f} - {target_wind_speed.max():.2f} m/s")
        
        # 检查是否存在接近45.8m/s的风速
        if target_wind_speed.max() > 40:
            print(f"  ✓ 发现超过40m/s的风速值: {target_wind_speed.max():.2f} m/s")
        elif target_wind_speed.max() > 30:
            print(f"  ✓ 发现超过30m/s的风速值: {target_wind_speed.max():.2f} m/s")
        else:
            print(f"  ❌ 未发现超过30m/s的风速值，最高仅为 {target_wind_speed.max():.2f} m/s")
        
        # 找出风速最高的时间和位置
        max_idx = np.unravel_index(target_wind_speed.argmax(), target_wind_speed.shape)
        max_time_idx = target_indices[max_idx[0]]
        max_lon_idx = max_idx[2]
        max_lat_idx = max_idx[1]
        
        max_time = dt_times[max_time_idx]
        max_lon = beijing_u_wind.longitude.values[max_lon_idx]
        max_lat = beijing_u_wind.latitude.values[max_lat_idx]
        max_speed = target_wind_speed[max_idx]
        
        print(f"  最高风速出现在: {max_time}")
        print(f"  位置: 经度 {max_lon:.4f}°, 纬度 {max_lat:.4f}°")
        print(f"  风速值: {max_speed:.2f} m/s")
    
    # 关于ERA5数据发布延迟的分析
    print(f"\n关于ERA5数据发布的重要说明:")
    print(f"1. ERA5数据通常有3-5个月的发布延迟")
    print(f"2. 从下载代码中可以看到明确的提示: '2025年数据通常有3-5个月延迟'")
    print(f"3. 当前日期: {datetime.now()}")
    print(f"4. 2025年的数据可能尚未完全发布或可用")
    print(f"5. 尝试下载未来或近期数据时，CDS API会返回'DATE OUT OF RANGE'错误")
    
    # 分析数据缺失的可能原因
    print(f"\n数据缺失或风速值不符的可能原因:")
    print(f"1. 数据发布延迟: 2025年4月的数据可能尚未完整发布")
    print(f"2. 数据下载不完整: 可能由于网络中断或其他原因导致下载的数据不完整")
    print(f"3. 数据精度限制: 使用的0.25°×0.25°分辨率可能无法捕捉到局部极端风速")
    print(f"4. 数据源差异: 提到的45.8m/s风速可能来自其他数据源或模型预测")
    print(f"5. 数据处理问题: 原始数据可能经过了处理或平滑，降低了极值")
    
    # 关闭数据集
    ds.close()
    print(f"\n分析完成!")
    
except Exception as e:
    print(f"读取NetCDF文件时出错: {str(e)}")
    import traceback
    traceback.print_exc()
