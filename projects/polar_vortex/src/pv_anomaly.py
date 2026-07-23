import xarray as xr
import pandas as pd
import numpy as np

# 1. 读取实际数据 (带内存优化)
data_path = "D:/NCL/cygwin/home/17443/mars/bin/era5_pv_2025_02-04.nc"
try:
    # 使用分块加载优化内存
    ds = xr.open_dataset(data_path, chunks={"valid_time": 10})
    print("实际数据维度：", list(ds.dims))
    print("时间点数量：", len(ds.valid_time))
except FileNotFoundError:
    print(f"错误：实际位势高度数据文件 {data_path} 不存在")
    exit(1)

# 2. 读取气候数据 (关键：重命名时间维度)
clim_path = "D:/NCL/cygwin/home/17443/mars/bin/PV_clim_2025_02-04.nc"
try:
    clim = xr.open_dataset(clim_path)
    print("原始气候数据维度：", list(clim.dims))
    
    # 重命名时间维度与实测数据一致
    clim = clim.rename({'time': 'valid_time'})
    print("修正后气候数据维度：", list(clim.dims))
    print("气候时间点数量：", len(clim.valid_time))
except FileNotFoundError:
    print(f"错误：气候数据文件 {clim_path} 不存在")
    exit(1)

# 3. 维度对齐检查
key_dims = ['pressure_level', 'latitude', 'longitude']
for dim in key_dims:
    if not ds[dim].equals(clim[dim]):
        print(f"维度 {dim} 不完全匹配，执行安全对齐...")
        clim = clim.reindex({dim: ds[dim]}, method="nearest")
        print(f"对齐后{dim}维度：", clim[dim].values[:5])

# 4. 创建日期匹配器 (核心优化)
'''
def get_day_str(time):
    """提取日期字符串(MM-DD)"""
    return f"{time .month.values:02d}-{time.dt.day.values:02d}"
'''

def get_day_str(dt64):
    """处理numpy.datetime64对象，返回MM-DD格式字符串"""
    ts = pd.Timestamp(dt64)  # 转换为pandas时间戳
    return f"{ts.month:02d}-{ts.day:02d}"  # 正确提取月和日

# 获取气候数据日期映射
clim_days = [get_day_str(t) for t in clim.valid_time.values]
clim_day_map = dict(zip(clim_days, clim.pv.values))

# 5. 分块计算异常值
anomaly_blocks = []
for i in range(0, len(ds.valid_time), 10):
    # 选择当前时间块
    chunk = ds.isel(valid_time=slice(i, i+10))
    actual_pv = chunk.pv
    
    # 获取当前块的日期标签
    chunk_days = [get_day_str(t) for t in chunk.valid_time.values]
    
    # 为每个时间点选择匹配的气候值
    clim_pv_list = []
    for day in chunk_days:
        if day in clim_day_map:
            clim_pv_list.append(clim_day_map[day])
        else:
            print(f"警告: {day} 无气候值，使用邻近值")
            # 用前后天平均值代替
            similar_days = [d for d in clim_days if d.startswith(day[:3])]
            clim_pv_list.append(clim.sel(valid_time=similar_days).pv.mean(dim='valid_time'))
    
    # 转换为xarray对象
    clim_pv = xr.concat(clim_pv_list, dim=chunk.valid_time)
    
    # 计算异常
    anomaly_chunk = actual_pv - clim_pv
    anomaly_blocks.append(anomaly_chunk)
    print(f"已完成: {i}-{min(i+10, len(ds.valid_time))}/{len(ds.valid_time)}")

# 合并所有结果
ds['pv_anomaly'] = xr.concat(anomaly_blocks, dim='valid_time')

# 6. 设置元数据
ds['pv_anomaly'].attrs.update(
    units='PVU',
    long_name='Potential Vorticity Anomaly',
    description='Deviation from the 2025-02-15 to 2025-04-30 climatological mean'
)

# 7. 分块保存结果
output_path = "D:/NCL/cygwin/home/17443/mars/bin/pv_anomaly_2025_02_04.nc"
chunk_size = 20  # 每次写入20个时间点
for i in range(0, len(ds.valid_time), chunk_size):
    chunk = ds.isel(valid_time=slice(i, i + chunk_size))
    if i == 0:
        chunk.to_netcdf(output_path, mode='w')
    else:
        chunk.to_netcdf(output_path, mode='a')
    print(f"已保存: {i}-{min(i+chunk_size, len(ds.valid_time))}/{len(ds.valid_time)}")

# 清理内存
del ds, clim

print(f"位势涡度异常计算完成！保存至: {output_path}")