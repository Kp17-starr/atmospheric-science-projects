# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
import xarray as xr
from datetime import datetime

def calculate_daily_max_wind_stats(nc_file_path, output_csv_path):
    """
    统计每日极大风速的u、v分量和矢量和速度，并保存为CSV文件
    
    参数:
    nc_file_path (str): 输入的NetCDF文件路径
    output_csv_path (str): 输出的CSV文件路径
    """
    print(f"正在处理文件: {nc_file_path}")
    
    try:
        # 读取NetCDF文件
        ds = xr.open_dataset(nc_file_path)
        print(f"成功读取数据，数据维度: {ds.dims}")
        print(f"可用变量: {list(ds.data_vars)}")
        
        # 检查必要的变量是否存在
        required_vars = ['u10', 'v10']  # ERA5中10m风速的标准变量名
        available_vars = list(ds.data_vars)
        
        # 如果找不到标准变量名，尝试查找可能的替代名称
        if not all(var in available_vars for var in required_vars):
            print("警告: 未找到标准变量名u10和v10，尝试查找其他可能的变量名...")
            # 查找包含u和v的变量
            u_vars = [var for var in available_vars if 'u' in var.lower() or 'zonal' in var.lower()]
            v_vars = [var for var in available_vars if 'v' in var.lower() or 'meridional' in var.lower()]
            
            if u_vars and v_vars:
                u_var = u_vars[0]
                v_var = v_vars[0]
                print(f"使用替代变量: {u_var} 作为u分量，{v_var} 作为v分量")
            else:
                raise ValueError("无法找到u和v分量的风速数据")
        else:
            u_var, v_var = 'u10', 'v10'
        
        # 分块处理风速数据，避免内存不足
        print("开始分块处理风速数据...")
        time_dim_name = [dim for dim in ds.dims if any(keyword in dim.lower() for keyword in ['time', 'date'])][0]
        
        # 自动检测时间维度名称
        time_dims = [dim for dim in ds.dims if any(keyword in dim.lower() for keyword in ['time', 'date'])]
        if time_dims:
            time_dim = ds[time_dims[0]]
            print(f"使用时间维度: {time_dims[0]}")
        else:
            raise ValueError("无法找到时间维度")
        
        # 获取经度和纬度数据
        lon_dim = [dim for dim in ds.dims if any(keyword in dim.lower() for keyword in ['lon', 'longitude'])][0]
        lat_dim = [dim for dim in ds.dims if any(keyword in dim.lower() for keyword in ['lat', 'latitude'])][0]
        longitudes = ds[lon_dim].values
        latitudes = ds[lat_dim].values
        print(f"使用经纬度维度: {lon_dim}, {lat_dim}")
        
        # 准备结果数据
        results = []
        
        # 按日期分组计算每日极大值
        # 获取所有唯一的日期
        dates = pd.to_datetime(time_dim.values).date
        unique_dates = sorted(list(set(dates)))
        
        print(f"找到 {len(unique_dates)} 个不同的日期，开始计算每日极大值及对应的经纬度...")
        
        for date in unique_dates:
            # 找出该日期的所有时间索引
            date_indices = [i for i, d in enumerate(dates) if d == date]
            
            if not date_indices:
                continue
            
            print(f"处理日期: {date.strftime('%Y-%m-%d')}，包含 {len(date_indices)} 个时间点")
            
            # 分块处理：只加载当天的数据
            day_slice = slice(date_indices[0], date_indices[-1] + 1)
            # 计算当天的风速矢量和（直接在xarray中计算，避免加载全部数据到内存）
            u_day = ds[u_var].isel({time_dim_name: day_slice}).values
            v_day = ds[v_var].isel({time_dim_name: day_slice}).values
            speed_day = np.sqrt(u_day**2 + v_day**2)
            
            # 计算该日期的极大值（空间上的极大值）
            max_speed = np.max(speed_day)
            
            # 找到极大风速对应的索引位置
            max_speed_idx = np.unravel_index(np.argmax(speed_day), speed_day.shape)
            # 获取对应的经度和纬度
            max_speed_lon = longitudes[max_speed_idx[-1]]
            max_speed_lat = latitudes[max_speed_idx[-2]]
            
            # 获取该位置的u和v分量值
            max_u = u_day[max_speed_idx]
            max_v = v_day[max_speed_idx]
            
            # 记录结果
            results.append({
                'date': date.strftime('%Y-%m-%d'),
                'max_u': max_u,
                'max_v': max_v,
                'max_wind_speed': max_speed,
                'max_speed_longitude': max_speed_lon,
                'max_speed_latitude': max_speed_lat
            })
        
        # 创建DataFrame并保存为CSV
        if results:
            df = pd.DataFrame(results)
            os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
            df.to_csv(output_csv_path, index=False, encoding='utf-8')
            print(f"\n每日极大风速统计结果已保存至: {output_csv_path}")
            print(f"\n结果预览:")
            print(df.head())
            return df
        else:
            print("未找到有效的数据进行统计")
            return None
            
    except Exception as e:
        print(f"处理过程中出现错误: {str(e)}")
        raise

def main():
    print(f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("====================================")
    print("每日极大风速统计程序")
    print("====================================")
    
    # 默认的输入和输出文件路径
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, 'data')
    
    # 查找data目录下的NetCDF文件
    nc_files = [f for f in os.listdir(data_dir) if f.endswith('.nc')]
    
    if not nc_files:
        print(f"错误: 在 {data_dir} 目录下未找到NetCDF文件(.nc)")
        print("请确保ERA5数据已下载完成")
        return
    
    print(f"找到 {len(nc_files)} 个NetCDF文件:")
    for i, nc_file in enumerate(nc_files, 1):
        print(f"{i}. {nc_file}")
    
        # 逐个NetCDF文件统计
        nc_file_path = os.path.join(data_dir, nc_files[i-1])
        print(f"\n将使用文件: {nc_file_path}")
    
        # 生成输出CSV文件名，添加_with_location后缀和时间戳以区分
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_csv_name = f"daily_max_wind_stats_with_location_{os.path.basename(nc_file_path).replace('.nc', '')}_{timestamp}.csv"
        output_csv_path = os.path.join(data_dir, output_csv_name)
    
        # 执行统计计算
        calculate_daily_max_wind_stats(nc_file_path, output_csv_path)
    
    print("\n====================================")
    print("统计完成!")
    print("====================================")

if __name__ == "__main__":
    main()