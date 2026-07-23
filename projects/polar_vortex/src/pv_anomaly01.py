import xarray as xr
import pandas as pd
import numpy as np
from pandas import Timestamp

# 修正的日期处理函数
def get_day_str(dt64):
    """处理numpy.datetime64对象，返回MM-DD格式字符串"""
    ts = pd.Timestamp(dt64)
    return f"{ts.month:02d}-{ts.day:02d}"

# 1. 读取实际数据
data_path = "D:/NCL/cygwin/home/17443/mars/bin/era5_pv_2025_02-04.nc"
try:
    ds = xr.open_dataset(data_path, chunks={"valid_time": 10})
    print("实际数据维度：", list(ds.dims))
    print("时间点数量：", len(ds.valid_time))
except FileNotFoundError:
    print(f"错误：实际位势高度数据文件 {data_path} 不存在")
    exit(1)

# 2. 读取气候数据
clim_path = "D:/NCL/cygwin/home/17443/mars/bin/PV_clim_2025_02-04.nc"
try:
    clim = xr.open_dataset(clim_path)
    print("原始气候数据维度：", list(clim.dims))
    
except FileNotFoundError:
    print(f"错误：气候数据文件 {clim_path} 不存在")
    exit(1)

# 3. 维度对齐
key_dims = ['pressure_level', 'latitude', 'longitude']
for dim in key_dims:
    if not ds[dim].equals(clim[dim]):
        print(f"维度 {dim} 不完全匹配，执行安全对齐...")
        clim = clim.reindex({dim: ds[dim]}, method="nearest")

# 4. 修正的气候数据处理
# 确保我们存储的是DataArray对象而不是原始值
clim_days = [get_day_str(t) for t in clim.valid_time.values]
# 关键修正：使用.isel()保留DataArray特性
clim_day_map = {day: clim.pv.isel(valid_time=i) 
                for i, day in enumerate(clim_days)}

# 5. 重新设计异常计算流程
anomaly_blocks = []
all_days = ds.valid_time.dt.strftime("%m-%d").values

for i in range(0, len(ds.valid_time), 10):
    # 处理当前时间块
    chunk = ds.isel(valid_time=slice(i, i+10))
    chunk_days = all_days[i:i+10]
    
    # 构建当前块的气候数据列表
    clim_data_list = []
    for day in chunk_days:
        if day in clim_day_map:
            # 获取对应的气候数据DataArray
            clim_data = clim_day_map[day]
        else:
            print(f"警告: {day} 无气候值，使用邻近值插值")
            # 查找最近日期的气候数据
            similar_day = min(
                clim_days, 
                key=lambda d: abs(int(d[:2])*30 + int(d[3:5]) - (int(day[:2])*30 + int(day[3:5])))
            )
            clim_data = clim_day_map[similar_day]
        
        # 确保是DataArray对象
        if not isinstance(clim_data, xr.DataArray):
            print(f"转换 {day} 数据为DataArray")
            clim_data = xr.DataArray(
                clim_data,
                dims=('pressure_level', 'latitude', 'longitude'),
                coords={
                    'pressure_level': ds.pressure_level,
                    'latitude': ds.latitude,
                    'longitude': ds.longitude
                }
            )
        clim_data_list.append(clim_data)
    
    # 正确合并气候数据
    # 创建时间坐标用于concat
    chunk_time = chunk.valid_time
    
    # 方法1：逐个时间点计算（避免concat问题）
    anomaly_chunk_list = []
    for j in range(len(chunk_days)):
        # 安全转换时间点
        try:
            time_point = Timestamp(chunk_time[j].values)  # 转换为标准时间戳
        except Exception as e:
            print(f"时间转换错误: {e}, 使用备用方案")
            time_point = pd.Timestamp.now().floor("D")  # 当天日期作为默认值
    
        # 计算异常值并扩展维度
        anomaly = chunk.pv.isel(valid_time=j) - clim_data_list[j]
        anomaly = anomaly.expand_dims(valid_time=[time_point])  # 使用安全转换的时间
    
        anomaly_chunk_list.append(anomaly)

     
    # 合并当前块结果
    anomaly_chunk = xr.concat(anomaly_chunk_list, dim='valid_time')
    anomaly_blocks.append(anomaly_chunk)
    print(f"已完成时间块 {i}-{i+10}")
print(f"anomaly_blocks={anomaly_blocks}")

# 合并所有结果
ds['pv_anomaly'] = xr.concat(anomaly_blocks, dim='valid_time')

# 6. 设置元数据
ds['pv_anomaly'].attrs.update(
    units='PVU',
    long_name='Potential Vorticity Anomaly',
    description='Deviation from the 2025-02-15 to 2025-04-30 climatological mean'
)

# 7. 保存结果
output_path = "D:/NCL/cygwin/home/17443/mars/bin/pv_anomaly_2025_02_04.nc"
ds.to_netcdf(output_path)

print(f"位势涡度异常计算完成！保存至: {output_path}")