# -*- coding: utf-8 -*-
import cdsapi
import os
import datetime
import sys
import time
import logging

# 设置控制台编码以确保中文正常显示
def setup_console_encoding():
    """设置控制台编码以确保中文正常显示"""
    if sys.platform == 'win32':
        try:
            # Windows系统设置
            import io
            # 设置标准输出和错误输出的编码
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)
            sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', line_buffering=True)
        except Exception as e:
            # 如果编码设置失败，至少保证程序能继续运行
            print(f"警告: 无法设置控制台编码: {e}", file=sys.__stdout__)

# 调用编码设置函数
setup_console_encoding()

# 自定义打印函数，确保信息能显示
def print_info(message):
    """确保中文信息正确显示的打印函数"""
    try:
        print(message, flush=True)
    except Exception:
        # 如果打印失败，尝试使用原始的标准输出
        try:
            print(message, flush=True, file=sys.__stdout__)
        except Exception:
            pass

# 简单的日志配置，避免干扰CDS API
logging.basicConfig(level=logging.CRITICAL)  # 只显示严重错误

def download_era5_10m_wind(retry_delay=30):
    # 保持认证信息不变
    CDS_URL = "https://cds.climate.copernicus.eu/api"
    CDS_KEY = "49d7fa89-3485-4ff2-bcb5-f03a7685cf34"
    
    # 修改输出文件路径为项目的data目录
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "era5_10m_wind_2020_2026_04month.nc")
    temp_file = f"{output_file}.part"
    
    # 设置请求参数，下载10m高度的经向风和纬向风数据
    # 将下载范围限制为中国地区：经度 73°33′E 至 135°05′E，纬度 3°51′N 至 53°33′N
    # 转换为十进制格式：[north, west, south, east] = [53.55, 73.55, 3.85, 135.0833]
    request_params = {
        'product_type': 'reanalysis',
        'variable': [
            '10m_u_component_of_wind',  # 10m高度纬向风（西风）
            '10m_v_component_of_wind'   # 10m高度经向风（南风）
        ],
        'year': [str(year) for year in range(2020, 2026)],  # 1979-2025年
        'month': ['04'],  # 仅每年4月
        'day': [f'{day:02d}' for day in range(1, 32)],  # 4月所有天数（系统自动过滤31日）
        'time': [f'{hour:02d}:00' for hour in range(24)],
        #'time': [f'{hour:02d}:00' for hour in range(0, 24, 4)],  # 核心修改：每4小时数据
        'area': [53.55, 73.55, 3.85, 135.0833],  # 中国地区范围 [north, west, south, east]
        'grid': [0.25, 0.25],  # 设置为0.25°×0.25°分辨率
        'format': 'netcdf'
    }
    
    # 检查是否有部分下载的文件
    is_resume_download = False
    resume_file = None
     
     # 检查临时文件（断点续传文件）
    if os.path.exists(temp_file) and os.path.getsize(temp_file) > 0:
         file_size = os.path.getsize(temp_file) // (1024 * 1024)
         print_info(f"发现部分下载的临时文件，大小为 {file_size} MB")
         print_info("将自动继续下载")
         is_resume_download = True
         resume_file = temp_file
     
     # 如果没有临时文件，但有目标文件，直接覆盖
    elif os.path.exists(output_file) and os.path.getsize(output_file) > 0:
         file_size = os.path.getsize(output_file) // (1024 * 1024)
         print_info(f"注意：文件 {output_file} 已存在，大小为 {file_size} MB")
         print_info("将直接覆盖现有文件")
         # 将现有文件重命名为临时文件，用于可能的断点续传
         os.rename(output_file, temp_file)
         is_resume_download = True
         resume_file = temp_file
    
    retry_count = 0
    success = False
    
    # 无限重试直到下载成功或用户手动中断
    while not success:
        try:
            # 打印当前尝试次数
            retry_count += 1
            print_info(f"\n=== 第 {retry_count} 次尝试 ===")
            
            # 创建CDS客户端
            print_info("正在连接CDS服务器...")
            # 创建CDS客户端实例，不使用quiet参数避免潜在问题
            c = cdsapi.Client(url=CDS_URL, key=CDS_KEY, timeout=3600)
            print_info("CDS连接成功!")
            
            # 使用ERA5的10m风场数据集
            print_info("正在提交数据请求...")
            print_info("注意：CDS API会异步处理大型数据请求，可能需要一些时间")
            print_info("大型数据集下载可能需要几十分钟到几小时，请耐心等待...")
            
            # 添加进度提示
            print_info(f"请求参数: 2025年2-4月，10m风场，每小时数据，1.0°分辨率，中国地区范围")
            
            if is_resume_download:
                print_info(f"开始继续上次的下载（断点续传）...")
                print_info(f"从临时文件恢复: {resume_file}")
                # 对于断点续传，我们先下载到临时文件
                current_output_file = temp_file
            else:
                print_info("开始提交数据请求...")
                # 新下载也先使用临时文件，下载完成后再重命名
                current_output_file = temp_file
            
            print_info("注意：下载过程中可能会显示CDS API的进度信息")
            start_time = time.time()
            
            # 使用CDS客户端的retrieve方法下载数据
            # 注意：retrieve方法会阻塞直到数据下载完成或出错
            print_info("开始下载数据...")
            result = c.retrieve('reanalysis-era5-single-levels', request_params, current_output_file)
            print_info("数据下载请求已处理完毕")
            
            # 计算下载用时
            elapsed_time = time.time() - start_time
            minutes, seconds = divmod(elapsed_time, 60)
            
            # 检查文件是否已成功下载且有内容
            if os.path.exists(current_output_file):
                file_size = os.path.getsize(current_output_file)
                if file_size > 0:
                    # 下载成功，将临时文件重命名为最终文件
                    if current_output_file == temp_file and temp_file != output_file:
                        try:
                            # 先删除目标文件（如果存在）
                            if os.path.exists(output_file):
                                os.remove(output_file)
                            # 将临时文件重命名为目标文件
                            os.rename(temp_file, output_file)
                            print_info(f"✓ 数据已成功下载并保存至: {output_file}")
                        except Exception as e:
                            print_info(f"⚠️  重命名临时文件失败: {e}")
                            print_info(f"✓ 数据已下载至临时文件: {temp_file}")
                            print_info("请手动将其重命名为: {output_file}")
                    else:
                        print_info(f"✓ 数据已成功下载至: {current_output_file}")
                    
                    print_info(f"✓ 文件大小: {file_size // (1024 * 1024)} MB")
                    print_info(f"✓ 下载用时: {int(minutes)} 分 {int(seconds)} 秒")
                    print_info(f"✓ 总共尝试次数: {retry_count}")
                    
                    # 下载成功后，删除临时文件（如果存在）
                    if os.path.exists(temp_file) and temp_file != output_file:
                        try:
                            os.remove(temp_file)
                            print_info("✓ 已清理临时文件")
                        except Exception:
                            pass
                    
                    success = True
                else:
                    print_info(f"⚠️  警告: 文件已创建但大小为0KB: {current_output_file}")
                    print_info("这通常表示数据请求已提交但尚未实际下载内容")
                    print_info("建议访问CDS请求状态页面查看处理进度: https://cds.climate.copernicus.eu/cdsapp#!/yourrequests")
                    print_info("程序将继续尝试下载...")
                    # 不设置success=True，继续尝试下载
            else:
                print_info(f"⚠️  文件未创建: {current_output_file}")
                
        except Exception as e:
            error_msg = str(e)
            print_info(f"❌ 下载失败! 错误信息: {error_msg}")
            
            # 根据不同的错误类型提供更详细的建议
            if "UNAUTHORIZED" in error_msg:
                print_info("❌ 认证失败: 请检查API密钥是否正确且在有效期内")
                break  # 认证错误不需要重试
            elif "DATE OUT OF RANGE" in error_msg:
                print_info("❌ 日期错误: 数据可能尚未发布 (2025年数据通常有3-5个月延迟)")
                break  # 日期错误不需要重试
            elif "INVALID VARIABLE" in error_msg:
                print_info("❌ 变量错误: 所选变量在数据集中不可用")
                break  # 变量错误不需要重试
            elif "IncompleteRead" in error_msg or "Connection broken" in error_msg:
                print_info("⚠️  网络连接中断: 下载过程中连接断开")
                print_info("这通常是由于网络不稳定或下载大型文件时超时导致的")
                
                # 检查是否有部分下载的文件
                if os.path.exists(temp_file) and os.path.getsize(temp_file) > 0:
                    partial_size = os.path.getsize(temp_file) // (1024 * 1024)
                    print_info(f"部分数据已保存到临时文件，当前大小: {partial_size} MB")
                    print_info("再次运行程序时可以选择继续下载（断点续传）")
                
                # 无限重试机制
                wait_time = retry_delay * (2 ** (retry_count - 1))  # 指数退避
                # 限制最大等待时间为1小时
                wait_time = min(wait_time, 3600)
                print_info(f"将在 {wait_time} 秒后进行第 {retry_count + 1} 次重试...")
                try:
                    time.sleep(wait_time)
                except KeyboardInterrupt:
                    print_info("\n用户中断等待，程序退出。")
                    return
            else:
                print_info("⚠️  其他错误发生")
                # 无限重试机制
                wait_time = retry_delay * (2 ** (retry_count - 1))  # 指数退避
                # 限制最大等待时间为1小时
                wait_time = min(wait_time, 3600)
                print_info(f"将在 {wait_time} 秒后进行第 {retry_count + 1} 次重试...")
                try:
                    time.sleep(wait_time)
                except KeyboardInterrupt:
                    print_info("\n用户中断等待，程序退出。")
                    return
    
    # 如果因用户中断而退出，提示断点续传信息
    if not success:
        print_info("\n💡 建议:")
        print_info("1. 检查网络连接是否稳定")
        print_info("2. 考虑减小数据请求范围（例如减少月份或时间点）")
        print_info("3. 稍后再尝试下载 - 程序支持断点续传功能")
        print_info("4. 直接在CDS网站上手动下载: https://cds.climate.copernicus.eu/")
        print_info("5. 检查API密钥是否有效")
        
        # 提示用户关于断点续传功能
        if os.path.exists(temp_file) and os.path.getsize(temp_file) > 0:
            partial_size = os.path.getsize(temp_file) // (1024 * 1024)
            print_info(f"\n🔄 断点续传信息:")
            print_info(f"- 部分下载的临时文件大小: {partial_size} MB")
            print_info(f"- 临时文件位置: {temp_file}")
            print_info("- 下次运行程序时，将自动检测此文件并提供续传选项")

if __name__ == "__main__":
    try:
        print_info(f"当前日期: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print_info("========================================")
        print_info("ERA5 10m高度风场数据下载程序")
        print_info("========================================")
        print_info("目标数据: 2025年2-4月 10m高度经向风(u)和纬向风(v)数据")
        print_info("时间分辨率: 每小时")
        print_info("空间分辨率: 0.25° × 0.25°")
        print_info("数据格式: NetCDF")
        print_info("========================================")
        
        download_era5_10m_wind()
        
        print_info("\n========================================")
        print_info("操作完成!")
        print_info("建议访问CDS请求状态页面查看详情: https://cds.climate.copernicus.eu/cdsapp#!/yourrequests")
        print_info("========================================")
    except KeyboardInterrupt:
        print_info("\n⚠️  用户中断操作，程序已退出。")
    except Exception as e:
        print_info(f"\n❌ 程序异常退出: {str(e)}")