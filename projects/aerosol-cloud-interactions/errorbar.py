import pandas as pd
import xarray as xr
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(dpi=250)
flatui = ["#376795", "#72bcd5", "#ffd06f", "#e76254"]
sns.palplot(sns.color_palette(flatui))

# 读取Excel文件，这边也要改路径
df = pd.read_excel('D:/Desktop/result/revise - sort_distance.xlsx')

# 提取温度和液态水含量、冰态水含量数据
temp_list = []
lwc_list = []
iwc_list = []

for index, row in df.iterrows():
    file_path = row['file path']
    starttime = row['start time']
    endtime = row['end time']

    with xr.open_dataset(file_path) as source_data:
        data = source_data.sel(time=slice(starttime, endtime))

        temp_list.append(data['trf'].values)
        lwc_list.append(data['lwc100'].values)
        iwc_list.append(data['iwcc'].values)

# 展平温度、液态水含量和冰态水含量数据
temp = np.concatenate(temp_list).flatten()
lwc = np.concatenate(lwc_list).flatten()
iwc = np.concatenate(iwc_list).flatten()

# 删除液态水含量小于0的数据点
indices_to_keep = np.where(lwc >= 0)[0]
temp = temp[indices_to_keep]
lwc = lwc[indices_to_keep]
iwc = iwc[indices_to_keep]

# 确保温度和冰态水含量与液态水含量的长度相同
min_length = min(len(temp), len(lwc), len(iwc))
temp = temp[:min_length]
lwc = lwc[:min_length]
iwc = iwc[:min_length]

# 计算lmf=iwc/(iwc+lwc) 使用列表推导式
lmf_list = [lwc / (iwc + lwc) if (iwc + lwc) != 0 else 0 for iwc, lwc in zip(iwc, lwc)]

# 将温度、液态水含量、冰态水含量和LMF合并为DataFrame
df_combined = pd.DataFrame({'temperature': temp, 'lwc': lwc, 'iwc': iwc, 'lmf': lmf_list})

# 创建温度区间列
temperature_bins = np.arange(-31.0, -7.0, 4)

# 根据温度区间进行分组，并计算均值和标准差
df_combined['temperature_bin'] = pd.cut(df_combined['temperature'], bins=temperature_bins, labels=False)
mean_std_df = df_combined.groupby('temperature_bin').agg({'lwc': ['mean', 'std'],
                                                          'iwc': ['mean', 'std'],
                                                          'lmf': ['mean', 'std']})

# 获取温度区间的中心值
temperature_centers = (temperature_bins[:-1] + temperature_bins[1:]) / 2

# 遍历循环，使所有label字号变大
fig, axs = plt.subplots(1, 3, figsize=(16, 8))

for ax in axs:
    ax.tick_params(axis='x', labelsize=16)
for ax in axs:
    ax.tick_params(axis='y', labelsize=16)

# 绘制LWC子图
axs[0].errorbar(x=mean_std_df['lwc']['mean'], y=temperature_centers,
                xerr=mean_std_df['lwc']['std'],
                fmt='o', markersize=16,
                capsize=10, capthick=5,
                linewidth=5,linestyle='',
                color=flatui[0])
# 在左上角添加序号
axs[0].text(0.05, 0.95, "(a)", transform=axs[0].transAxes, fontsize=18, va='top', ha='left')
#axs[0].set_title('LWC Grouped by Temperature')
axs[0].set_xlabel('LWC/g m\u00b3',fontsize = 15)
axs[0].set_ylabel('Temperature/℃',fontsize = 16)
axs[0].set_xscale('log')
axs[0].set_xlim(1e-3,1)
axs[0].set_ylim(-31.5, -11)
axs[0].grid(axis='y')
axs[0].invert_yaxis()
axs[0].set_yticks(temperature_centers)

# 绘制IWC子图
axs[1].errorbar(x=mean_std_df['iwc']['mean'], y=temperature_centers,
                xerr=mean_std_df['iwc']['std'],
                 fmt='o',markersize=16,
                capsize=10,capthick=5,
                linewidth=5,linestyle='',
                color=flatui[1])
# 在左上角添加序号
axs[1].text(0.05, 0.95, "(b)", transform=axs[1].transAxes, fontsize=18, va='top', ha='left')
#axs[1].set_title('IWC Grouped by Temperature')
axs[1].set_xlabel('IWC/g m\u00b3',fontsize = 15)
axs[1].set_xscale('log')
axs[1].set_xlim(1e-6,1)
axs[1].set_ylim(-31.5, -11)
axs[1].grid(axis='y')
axs[1].invert_yaxis()
axs[1].set_yticks(temperature_centers)
#axs[1].legend(fontsize=16)

import matplotlib.ticker as ticker

# 绘制LMF子图
axs[2].errorbar(x=mean_std_df['lmf']['mean'], y=temperature_centers,
                xerr=mean_std_df['lmf']['std'],
                fmt='o', markersize=16,
                capsize=10, capthick=5,
                linewidth=5, linestyle='',
                color=flatui[2])
# 在左上角添加序号
axs[2].text(0.05, 0.95, "(c)", transform=axs[2].transAxes, fontsize=18, va='top', ha='left')
# 设置 x 轴标签和刻度
axs[2].set_xlabel('Liquid mass fraction', fontsize=15)
#axs[2].set_xscale('log')
axs[2].grid(axis='y')
axs[2].invert_yaxis()
axs[2].set_yticks(temperature_centers)  # 设置y轴刻度为errorbar所在位置的数值
#axs[2].set_xlim(0, 1.1)
axs[2].set_ylim(-11, -31.5)
#axs[2].legend(fontsize=16)

plt.tight_layout()

# 这边需要改路径
plt.savefig('D:/Desktop/errorbar_new/errorbar.png')

