import xarray as xr
import os
from glob import glob
import warnings
warnings.filterwarnings('ignore')  # 屏蔽无关警告

def check_nc_file(file_path):
    """校验单个nc文件是否可读，返回可用的引擎类型"""
    engines = ['netcdf4', 'h5netcdf', 'scipy']
    for engine in engines:
        try:
            ds = xr.open_dataset(file_path, engine=engine, decode_times=False)
            ds.close()
            print(f"✅ 文件 {os.path.basename(file_path)} 可用，适配引擎：{engine}")
            return engine
        except Exception as e:
            print(f"❌ 引擎 {engine} 读取 {os.path.basename(file_path)} 失败：{str(e)[:100]}")
    return None

def merge_nc_files(input_dir, output_file, time_dim='valid_time', skip_broken=True):
    """
    合并指定目录下所有nc文件（兼容多种格式，跳过损坏文件）
    
    参数：
    input_dir: str - 存放nc文件的目录路径
    output_file: str - 输出的合并后nc文件路径
    time_dim: str - 时间维度的名称（通常是'time'）
    skip_broken: bool - 是否跳过损坏/不可读的文件
    """
    # 1. 获取目录下所有nc文件（按文件名排序）
    nc_files = sorted(glob(os.path.join(input_dir, "*.nc")))
    if not nc_files:
        raise ValueError(f"目录 {input_dir} 下未找到任何nc文件！")
    
    # 2. 筛选可用的文件和适配的引擎
    valid_files = []
    valid_engine = None
    broken_files = []
    
    print("🔍 开始校验文件格式...")
    for file in nc_files:
        # 处理路径含中文/特殊字符问题：转为绝对路径+纯英文临时名（可选）
        file_abs = os.path.abspath(file)
        try:
            # 先尝试自动检测引擎
            engine = check_nc_file(file_abs)
            if engine:
                valid_files.append(file_abs)
                # 统一所有文件的引擎（避免合并时引擎冲突）
                if not valid_engine:
                    valid_engine = engine
            else:
                broken_files.append(file_abs)
        except Exception as e:
            broken_files.append(file_abs)
            print(f"⚠️ 文件 {os.path.basename(file)} 校验异常：{str(e)[:50]}")
    
    # 处理损坏文件
    if broken_files and skip_broken:
        print(f"\n⚠️ 发现 {len(broken_files)} 个损坏/不可读文件，已跳过：")
        for f in broken_files:
            print(f"  - {os.path.basename(f)}")
    elif broken_files and not skip_broken:
        raise ValueError(f"发现 {len(broken_files)} 个损坏文件，且skip_broken=False，终止合并")
    
    if not valid_files:
        raise ValueError("❌ 没有可用的nc文件，无法合并！")
    
    print(f"\n📌 有效文件数：{len(valid_files)}，使用引擎：{valid_engine}")
    print("开始合并...")
    
    
    # 降级方案：逐个打开再拼接（兼容更多格式）
  
    ds_list = []
    for file in valid_files:
        try:
            ds_single = xr.open_dataset(file, engine=valid_engine)
            print(ds_single)
            ds_list.append(ds_single)
        except:
            if skip_broken:
                print(f"跳过文件：{os.path.basename(file)}")
                continue
            else:
                raise
    ds = xr.concat(ds_list, dim=time_dim)
    
    # 4. 验证并保存
    if time_dim not in ds.dims:
        raise ValueError(f"数据集中未找到时间维度 '{time_dim}'，请检查！")
    
    # 保存（指定引擎，避免格式问题）
    encoding = {var: {'zlib': True, 'complevel': 4} for var in ds.data_vars}
    ds.to_netcdf(
        output_file,
        engine='netcdf4',  # 输出为标准netcdf4格式
        encoding=encoding,
        format='NETCDF4'
    )
    
    # 5. 收尾
    ds.close()
    print(f"\n🎉 合并完成！输出文件：{output_file}")
    print(f"📅 时间范围：{ds[time_dim].min().values} 至 {ds[time_dim].max().values}")
    print(f"📊 数据维度：{ds.dims}")

# ------------------- 调用示例 -------------------
if __name__ == "__main__":
    # 注意：路径尽量用纯英文，避免中文/特殊字符！
    input_directory = r"E:\yy_reading\code\data"  # r前缀避免转义，纯英文路径
    output_nc_file = r"E:\yy_reading\code\data\merge\era5_wind_fg10_1979_2025mon4.nc"
    
    try:
        # skip_broken=True：跳过损坏文件；False：遇到损坏文件直接终止
        merge_nc_files(input_directory, output_nc_file, skip_broken=True)
    except Exception as e:
        print(f"\n❌ 合并失败：{e}")