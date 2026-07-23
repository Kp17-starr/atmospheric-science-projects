# -*- coding: utf-8 -*-
"""
Created on Thu Dec 19 14:24:45 2024

@author: 24331
"""

def save_variable(v,filename):
    f=open(filename,'wb')
    pickle.dump(v,f)
    f.close()
    return filename
def load_variable(filename):
    f=open(filename,'rb')
    r=pickle.load(f)
    f.close()
    return r

from sklearn.cluster import KMeans
import xarray as xr
import netCDF4 as nc
import numpy as np
from netCDF4 import Dataset
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import pickle
import struct
import geopandas as gpd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import ListedColormap
from cnmaps import get_adm_maps, draw_maps,clip_contours_by_map, draw_map


var_str_list = ['ssrd','Vspeed','rou','E1']
var_num = 3#0,1,2,3
var_str = var_str_list[var_num]


'''读取 .nc 文件'''

file_path = 'D:\\reading_yy\\'+var_str+'_monthmean1979-2023_XinjiangOnly.nc'  # 文件路径
nf = nc.Dataset(file_path,engine='python',encoding = 'gb18030')
#[81lat,121 lon,540 time]
ssrd = np.array(nf.variables[var_str][:].data)#[4:,67:72,:540]

#[50,49.75,...,30]81个
latitudes = np.array(nf.variables['latitude'][:].data)
#[70,70.25,...,100]121个
longitudes = np.array(nf.variables['longitude'][:].data)
nf.close()

'''将[lat,lon,time]展开为[lat*lon,time]方便kmeans分类'''
n_lat, n_lon, n_time = ssrd.shape
ssrd[ssrd == 9.96921e+36] = np.nan

# 1. 扁平化 ssrd 数据并记录有效的经纬度
valid_latitudes = []
valid_longitudes = []
ssrd_flat = np.zeros((n_time, 2814))  # 记录每个月的有效数据

for time_num in range(n_time):
    lat_lon_num = 0
    for lat_num in range(n_lat):
        for lon_num in range(n_lon):
            if not np.isnan(ssrd[lat_num, lon_num, time_num]):  # 判断该数据是否有效
                valid_latitudes.append(latitudes[lat_num])
                valid_longitudes.append(longitudes[lon_num])
                ssrd_flat[time_num, lat_lon_num] = ssrd[lat_num, lon_num, time_num]
                lat_lon_num += 1

# 2. 使用 KMeans 对 ssrd_flat 进行聚类
k_means_ca = KMeans(n_clusters=4, max_iter=10000).fit_predict(ssrd_flat.T)  # 聚类结果


import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# 假设 ssrd_flat 是你已经预处理的（形状为 [2814, 540]）数据
# ssrd_flat 是一个 2D 数组，形状为 [样本数, 时间步数]
'''画出kmeans决定分几个区的折线图
肘部法则：在图中，聚类数与 SSE（误差平方和）之间的关系应该显示出一个明显的“肘部”，
即聚类数增多时，SSE 的减少速率明显减缓的位置。通常这个位置就是合适的聚类数。 '''
# 聚类数范围
cluster_range = range(1, 11)  # 聚类数从 1 到 10

# 存储每个聚类数的 SSE（误差平方和）
sse = []

# 计算不同聚类数下的 SSE
for k in cluster_range:
    kmeans = KMeans(n_clusters=k, max_iter=10000)
    kmeans.fit(ssrd_flat.T)  # 注意：我们对 ssrd_flat 的转置进行聚类
    sse.append(kmeans.inertia_)  # inertia_ 为误差平方和

# 绘制肘部法则折线图
plt.figure(figsize=(8, 6))
plt.plot(cluster_range, sse, marker='o', linestyle='-', color='b')
plt.title('KMeans Elbow Method: SSE vs Number of Clusters', fontsize=16)
plt.xlabel('Number of Clusters', fontsize=14)
plt.ylabel('SSE (Sum of Squared Errors)', fontsize=14)
plt.grid(True)
plt.show()










# 3. 将聚类标签恢复到原始经纬度网格
k_means_reshaped = np.full((n_lat, n_lon), np.nan)  # 创建一个空的二维数组

# 依据有效数据的经纬度将聚类标签填充回原始经纬度网格
for time_num in range(n_time):
    lat_lon_num = 0
    for lat_num in range(n_lat):
        for lon_num in range(n_lon):
            if not np.isnan(ssrd[lat_num, lon_num, time_num]):  # 判断该数据是否有效
                k_means_reshaped[lat_num, lon_num] = k_means_ca[lat_lon_num]+1
                lat_lon_num += 1
# 2.1 把结果输出到nc文件
#结果保存到nc文件
#定义一个nc数据结构
ds_kmean_result=xr.Dataset(
    data_vars={
        'E1': (['latitude', 'longitude'], np.random.rand(len(latitudes), len(longitudes)))        
    },
    coords={
        'longitude': longitudes,
        'latitude': latitudes
    }
)
ds_kmean_result['E1'].data = k_means_reshaped
kmeans_result_file='D:\\reading_yy\\E1_kmeans_result.nc'           
ds_kmean_result.to_netcdf(kmeans_result_file)

# 4. 可视化聚类结果（等值线填色图）
fig, ax = plt.subplots(figsize=(10, 8), subplot_kw={'projection': ccrs.PlateCarree()})
ax.set_extent([longitudes.min(), longitudes.max(), latitudes.min(), latitudes.max()])  # 设置地图范围

# 5. 绘制等值线填色图
# 使用 plt.contourf 或 ax.contourf 绘制等值线填色图
# cmap = plt.get_cmap('viridis', int(np.nanmax(k_means_reshaped) + 1))  # 创建颜色映射
# 自定义颜色列表
colors = ['#FD0D0C', '#FE6101', '#FEAC01', '#FEEE02', '#A8E00B', '#30A807', '#0160E5', '#5501F2']
cmap = ListedColormap(colors)

# 绘制等值线填色图
contour = ax.contourf(longitudes, latitudes, k_means_reshaped, levels=np.arange(-0.5, np.nanmax(k_means_reshaped) + 1, 1),
                      cmap=cmap, transform=ccrs.PlateCarree())

# 6. 添加地图特征（海岸线、国界等）
ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
ax.add_feature(cfeature.BORDERS, linestyle=':', linewidth=0.5)
ax.add_feature(cfeature.LAND, facecolor='lightgray', edgecolor='black')

'''绘制新疆市级边界'''
'''
# 加载全国市级边界 Shapefile
shapefile_path = 'city_shp/city.shp'  # 修改为你下载的 Shapefile 路径
gdf = gpd.read_file(shapefile_path)

# 查看 Shapefile 数据的列，确保能找到用于过滤新疆市区的列
print(gdf.columns)  # 打印数据的列名
gdf['pr_name']
# 假设 Shapefile 中有 'province' 列，表示省份
# 根据省份筛选出新疆的市级边界
xinjiang_gdf = gdf[gdf['pr_name'] == '新疆维吾尔自治区']

xinjiang_gdf.plot(ax=ax, facecolor='none', edgecolor='black', linewidth=1)
'''
map_polygon = get_adm_maps(province='新疆维吾尔自治区', record='first', only_polygon=True)
province = get_adm_maps(province='新疆维吾尔自治区', level='市')
#设置是否白化，白化必须基于一条边界（map_polygon）
clip_contours_by_map(contour, map_polygon)
    #draw_maps(map_polygon,linewidth=0.8, color='k')   #绘制全部省份地图
draw_maps(province,linewidth=0.8, color='k')   #绘制全部省份地图
    #刻度设置

# 7. 添加颜色条
# cbar_ax = fig.add_axes([0.15, 0.08, 0.7, 0.02])  # [left, bottom, width, height]
# cbar = plt.colorbar(contour, cax=cbar_ax, orientation='vertical')
# cbar.ax.tick_params(labelsize=22)

cbar = plt.colorbar(contour, ax=ax, orientation='vertical')#, label='Cluster ID')
cbar.ax.tick_params(labelsize=22)

# 设置 colorbar 刻度为每两个值之间显示最小值~最大值，例如 1~2，2~3
ticks = np.arange(0, np.nanmax(k_means_reshaped) + 1, 1)
tick_labels = [f'C{int(i+1)}' for i in ticks[:]]  # 创建区间标签，如 "1~2", "2~3"
cbar.set_ticks(ticks[:] + 0.05)  # 设置刻度位置为区间的中间
cbar.set_ticklabels(tick_labels)  # 设置刻度标签


# 8. 添加标题
fig.suptitle('K-means Clustered ' + var_str + ' Data of Xinjiang Region', fontsize=30-6, y=0.94)

# 9. 显示图像
plt.show()



