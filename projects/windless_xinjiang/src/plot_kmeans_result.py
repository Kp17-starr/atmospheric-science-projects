import numpy as np
import matplotlib.pyplot as plt
import array
import xarray as xr
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter,LatitudeFormatter
from cnmaps import get_adm_maps, draw_maps,clip_contours_by_map, draw_map
from matplotlib.ticker import MaxNLocator
from sklearn.cluster import KMeans
#结果保存到nc文件
kmeans_result_file='D:\\reading_yy\\E1_kmeans_result.nc'           

#读文件
f1=xr.open_dataset(kmeans_result_file)
lats=f1['latitude'].data
lons=f1['longitude'].data


map_polygon = get_adm_maps(province='新疆维吾尔自治区', record='first', only_polygon=True)
province = get_adm_maps(province='新疆维吾尔自治区', level='市')
  

#画图网格
X,Y = np.meshgrid(lons,lats)
#figure和ax设置
fig = plt.figure(figsize=(60,80),dpi=200)
#plt.figure(1)
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体为黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决保存图像时负号'-'显示为方块的问题
proj = ccrs.PlateCarree()
#地图坐标刻度范围[最小经度，最大经度，最小纬度，最大纬度]
region=[74,96,34,51]

#for i in cluster:

sel_val1=f1.sel(latitude=lats,longitude=lons)
da1=sel_val1['E1'].data
    
ax1 = plt.axes(projection=proj)
ax1.set_extent(region,crs = proj)  #设置区域与需要画图的区域范围一致
con1 = ax1.contourf(lons,lats,da1,cmap='RdYlBu_r',extend='both')  #色卡反向
    #设置是否白化，白化必须基于一条边界（map_polygon）
clip_contours_by_map(con1, map_polygon)
    #draw_maps(map_polygon,linewidth=0.8, color='k')   #绘制全部省份地图
draw_maps(province,linewidth=0.8, color='k')   #绘制全部省份地图
    #刻度设置
ax1.set_xticks([70,75,80,85,90,95,100])  #指定要显示的经纬度
ax1.set_yticks([30,35,40,45,50])
ax1.xaxis.set_major_formatter(LongitudeFormatter())  #刻度格式转换为经纬度样式
ax1.yaxis.set_major_formatter(LatitudeFormatter())
ax1.tick_params(axis='x',top=True,which='major',direction='in',length=8,width=1.5,labelsize=12,pad=10)  #刻度样式
ax1.tick_params(axis='y',right=True,which='major',direction='in',length=8,width=1.5,labelsize=12,pad=10)
    #colorbar颜色条
l,b,w,h = 0.85, 0.1, 0.03, 0.58
rect = [l,b,w,h]
cbar_ax = fig.add_axes(rect)
    #cb = fig.colorbar(con1, cax = cbar_ax,orientation='vertical',spacing='proportional')#比例颜色成比例显示
cb1 = fig.colorbar(con1, cax = cbar_ax,orientation='vertical',spacing='uniform')#uniform
    #设置图例数值刻度为整数

    #cb.ax.yaxis.set_major_locator(MaxNLocator(integer=True)) 
    #cb.ax.yaxis.set_major_locator(plt.MultipleLocator((y1-y0)/interval))
ytitle='小时数'
    
cb1.set_label(ytitle,fontsize=12)
cb1.ax.tick_params(labelsize=12)

    #标题
titlename=input('输入标题（1979-2023新疆月平均日无风无光小时数（k-means分区1））')#'1979-2023新疆月平均日无风无光小时数k-means分区'
plt.suptitle(titlename,fontsize=18,y=0.97)
plt.savefig('D:\\reading_yy\\figure\\'+titlename+'.jpg',bbox_inches = 'tight')  #完整保存图片
plt.show()