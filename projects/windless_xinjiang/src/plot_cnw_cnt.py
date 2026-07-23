import numpy as np
import matplotlib.pyplot as plt
import array
import xarray as xr
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter,LatitudeFormatter
from cnmaps import get_adm_maps, draw_maps,clip_contours_by_map, draw_map
from matplotlib.ticker import MaxNLocator

def mergeYearsCnt(filetype1,season):
    data=filename = "e:\\yy_reading\\results\\"+filetype1+"1979"+season+".nc"
    
    f1 = xr.open_dataset(filename)
    lats = f1['lat'].data
    lons = f1['lon'].data
    data=f1['non_wind_count'].data

    for year in slice("1980","2023"):
        filename = "e:\\yy_reading\\results\\"+filetype1+year+season+".nc"
        #读取文件
        f1 = xr.open_dataset(filename)
        da=f1['non_wind_count'].data
        #逐年次数累加
        data=data+da
    return data



filetype=input('输入文件类型（例如：nonWind_count_1h_）')
season=input('输入季节（例如：_spring）')
titlename=input('输入专题图标题：')
ytitle='次数（次/年）'#input('输入纵轴单位：')

#读取文件
data=filename = "e:\\yy_reading\\results\\"+filetype+"1979"+season+".nc"
    
f1 = xr.open_dataset(filename)
lats = f1['lat'].data
lons = f1['lon'].data
data=f1['non_wind_count'].data

for y in list(range(1980,2024)):
    year=str(y)
    filename = "e:\\yy_reading\\results\\"+filetype+year+season+".nc"
    #读取文件
    f1 = xr.open_dataset(filename)
    da=f1['non_wind_count'].data
    #逐年次数累加
    data=data+da
data=data/(2023-1979+1)

print("count  continous")  
cnt_min=int(np.min(data))
cnt_max=int(np.max(data))
print(f"最大值{cnt_max}  最小值{cnt_min}")            

map_polygon = get_adm_maps(province='新疆维吾尔自治区', record='first', only_polygon=True)
province = get_adm_maps(province='新疆维吾尔自治区', level='市')
  

#画图网格
X,Y = np.meshgrid(lons,lats)
#figure和ax设置
fig = plt.figure(figsize=(60,80),dpi=200)

plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体为黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决保存图像时负号'-'显示为方块的问题
proj = ccrs.PlateCarree()
#地图坐标刻度范围[最小经度，最大经度，最小纬度，最大纬度]
region=[74,96,34,51]
ax = plt.axes(projection=proj)
ax.set_extent(region,crs = proj)  #设置区域与需要画图的区域范围一致
#ax.add_feature(cfeature.COASTLINE.with_scale('50m'))  #海岸线

#contourf等高线填色图
#风速平均值
#con1 = ax.contourf(lons,lats,uv_mean,cmap='RdYlBu_r',extend='both')  #色卡反向
#无风事件次数
y0=int(input('输入颜色分类数值最小值：'))
y1=int(input('输入颜色分类数值最大值：'))
interval=int(input('输入间隔数：'))

#con1 = ax.contourf(lons,lats,data,cmap='RdYlBu_r',levels=np.linspace(y0, y1, interval+1),extend='both')  #色卡反向
con1 = ax.contourf(lons,lats,data,cmap='RdYlBu_r',extend='both')  #色卡反向
#设置是否白化，白化必须基于一条边界（map_polygon）
clip_contours_by_map(con1, map_polygon)
#draw_maps(map_polygon,linewidth=0.8, color='k')   #绘制全部省份地图
#刻度设置
ax.set_xticks([70,75,80,85,90,95,100])  #指定要显示的经纬度
ax.set_yticks([30,35,40,45,50])
ax.xaxis.set_major_formatter(LongitudeFormatter())  #刻度格式转换为经纬度样式
ax.yaxis.set_major_formatter(LatitudeFormatter())
ax.tick_params(axis='x',top=True,which='major',direction='in',length=8,width=1.5,labelsize=12,pad=10)  #刻度样式
ax.tick_params(axis='y',right=True,which='major',direction='in',length=8,width=1.5,labelsize=12,pad=10)

#colorbar颜色条
l,b,w,h = 0.85, 0.1, 0.03, 0.58
rect = [l,b,w,h]
cbar_ax = fig.add_axes(rect)
#cb = fig.colorbar(con1, cax = cbar_ax,orientation='vertical',spacing='proportional')#比例颜色成比例显示
cb = fig.colorbar(con1, cax = cbar_ax,orientation='vertical',spacing='uniform')#uniform

#设置图例数值刻度为整数

#cb.ax.yaxis.set_major_locator(MaxNLocator(integer=True)) 
#cb.ax.yaxis.set_major_locator(MaxNLocator(interval)) 
#cb.ax.yaxis.set_major_locator(plt.MultipleLocator(200))



cb.set_label(ytitle,fontsize=12)
cb.ax.tick_params(labelsize=12)


#标题
plt.suptitle(titlename,fontsize=18,y=0.97)
plt.savefig('E:\\yy_reading\\figure\\'+titlename+'.jpg',bbox_inches = 'tight')  #完整保存图片
plt.show()