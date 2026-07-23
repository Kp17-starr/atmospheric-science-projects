import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import os
import pandas as pd
import xarray as xr
import datetime

# 定义处理函数
def process_nc(file_path, start_time, end_time):
    data = xr.open_dataset(file_path)

    # 选择特定时间段内的数据
    selected_data = data.sel(time=slice(start_time, end_time))

    time = data.sel(time=slice(start_time, end_time)).time.data
    hw = data.sel(time=slice(start_time, end_time)).hw.data
    lwc = data.sel(time=slice(start_time, end_time)).lwc100.data
    temp = data.sel(time=slice(start_time, end_time)).trf.data
    FSSP = data.sel(time=slice(start_time, end_time)).CONCF_IBL.data
    DC = data.sel(time=slice(start_time, end_time)).concic.data
    C2DC_IBR = data.sel(time=slice(start_time, end_time)).C2DC_IBR.data[:, 0, :]
    CFSSP_IBL = data.sel(time=slice(start_time, end_time)).CFSSP_IBL.data[:, 0, :]
    fig, axs = plt.subplots(7, 1, figsize=(10, 20))

    # 绘制hw子图
    axs[0].plot(time, hw, color='black')
    axs[0].set_xlabel('Time(UTC)')
    axs[0].set_ylabel('w/m s\u207b\u00b9')

    # 绘制lwc子图
    axs[1].plot(time, lwc, color='black')
    axs[1].set_xlabel('Time(UTC)')
    axs[1].set_ylabel('LWC/g m\u207b\u00b3')

    # 绘制temperature子图
    axs[2].plot(time, temp, color='black')
    axs[2].set_xlabel('Time(UTC)')
    axs[2].set_ylabel('Temperature/°C')

    # 绘制FSSP子图
    axs[3].plot(time, FSSP, color='black')
    axs[3].set_xlabel('Time(UTC)')
    axs[3].set_ylabel('NC(FSSP)/cm\u207b\u00b3')

    # 绘制2DC子图
    axs[4].plot(time, DC, color='black')
    axs[4].set_xlabel('Time(UTC)')
    axs[4].set_ylabel('NC(2D-C)/L\u207b\u00b9')

    # 绘制FSSP_IBL子图的二维彩图
    im1 = axs[5].imshow(CFSSP_IBL.T, cmap='viridis', aspect='auto')
    axs[5].set_xlabel('Time(s)')
    axs[5].set_ylabel('Size Bin')
    axs[5].set_ylim(10, 0)
    axs[5].invert_yaxis()

    # 绘制C2DC_IBR子图的二维彩图
    im2 = axs[6].imshow(C2DC_IBR.T, cmap='viridis', aspect='auto')
    axs[6].set_xlabel('Time(s)')
    axs[6].set_ylabel('Size Bin')
    axs[6].set_ylim(10, 0)
    axs[6].invert_yaxis()

    # 调整子图之间的间距
    plt.subplots_adjust(hspace=0)

    # 创建标题
    title = f"{start_time.year}_{start_time.strftime('%m%d')}_{start_time.strftime('%H:%M:%S')}_{end_time.strftime('%H:%M:%S')}"
    plt.suptitle(title)

    # 使用make_axes_locatable函数创建新轴
    divider1 = make_axes_locatable(axs[-2])
    divider2 = make_axes_locatable(axs[-1])

    # 创建colorbar轴并调整其位置和大小
    cax1 = divider1.append_axes("right", size="5%", pad=0.1)
    cax2 = divider2.append_axes("right", size="5%", pad=0.1)

    # 添加colorbar到新轴上
    cbar1 = plt.colorbar(im1, cax=cax1)
    cbar2 = plt.colorbar(im2, cax=cax2)

    # 在右侧添加新的y轴，并禁用刻度
    ax2 = axs[-2].twinx()
    ax2.tick_params(axis='y', which='both', left=False, right=False, labelleft=False, labelright=False)
    ax3 = axs[-1].twinx()
    ax3.tick_params(axis='y', which='both', left=False, right=False, labelleft=False, labelright=False)
    ax2.yaxis.set_label_coords(1.05, 0.5)
    ax3.yaxis.set_label_coords(1.05, 0.5)
    # 设置右侧标签
    ax2.set_ylabel('FSSP')
    ax3.set_ylabel('2D-C')

    # 调整子图位置
    plt.subplots_adjust(top=0.95, bottom=0.05, left=0.1, right=0.9, hspace=0.3)

    # 保存图片并添加标题
    file_name = os.path.basename(file_path).split('.')[0] + '_' + start_time.strftime('%Y%m%d_%H%M%S')
    folder_path = 'D:/Desktop/special_case'
    save_path = os.path.join(folder_path, file_name + '.png')

    plt.savefig(save_path)
    plt.close()

# 读取Excel文件
df = pd.read_excel('D:/Desktop/result/revise - sort_distance.xlsx')

# 处理每一条数据
for index, row in df.iterrows():
    file_path = row['file path']
    start_time = row['start time']
    end_time = row['end time']

    start_time = datetime.datetime.strptime(start_time.strftime('%Y-%m-%d %H:%M:%S'), '%Y-%m-%d %H:%M:%S')
    end_time = datetime.datetime.strptime(end_time.strftime('%Y-%m-%d %H:%M:%S'), '%Y-%m-%d %H:%M:%S')

    process_nc(file_path, start_time, end_time)
