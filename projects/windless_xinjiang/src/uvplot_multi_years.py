import numpy as np
import pandas as pd
#rolling窗口从左边开始与数据对齐滑动
from pandas.api.indexers import FixedForwardWindowIndexer
import matplotlib.pyplot as plt
import array
import xarray as xr
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter,LatitudeFormatter
from cnmaps import get_adm_maps, draw_maps,clip_contours_by_map, draw_map
from matplotlib.ticker import MaxNLocator
#列表数组最大值小于2.5返回1，用于连续无风计数
def cnt2_5(data):
    a=data.max()
    if a<2.5:
        return 1
    else:
        return 0
#列表数组最大值[2.5..5.4) 返回1，用于连续无风计数
def cnt25_54(data):
    a=data.max()
    if (a>=2.5) and (a<5.4):
        return 1
    else:
        return 0
#弥补通过rolling窗口函数步长1连续移动窗口统计连续小时数计数时，如果连续无风时次大于窗口size时
# 计数重复问题
#对数值为0 or 1的列表各单元求和，如果大于1，返回1.  
#数据样例[1,1,0,0]=1 [1,1,1,1]=1 [0,0,0,0]=0
def del_repeat_count(data):
    a=data.sum()
    if a>=1:
        return 1
    else:
        return 0

year_num=input('输入nc文件所属年（格式实例：2016）：')
filename='E:\\yy_reading\\'+year_num+'.nc'#input('输入nc文件位置：')
vfilename=input('输入v分量nc文件名：')
filenamev='E:\\yy_reading\\'+vfilename #input('输入v分量nc文件名：')
titlename='2023年7月新疆10m平均风速分布图'#input('输入专题图标题：')
ytitle='平均风速（m/s）'#input('输入图例单位：')

#读取文件
f1 = xr.open_dataset(filename)
fv = xr.open_dataset(filenamev)
print(fv)

#文件信息

#提取数据
#time = f1['ncl0'].data
#lat = 35+f1['ncl1'].data*0.25
#lon = 75+f1['ncl2'].data*0.25

times = f1['time'].data
lats = f1['latitude'].data
lons = f1['longitude'].data
 
las=f1['latitude'].data
los=f1['longitude'].data

#进行1小时无风次数计算统计
u10 = f1['u10'].data
seldata= fv.sel(time=slice(year_num+"-01-01T00:00:00",year_num+"-12-31T23:00:00"),latitude=las,longitude=los)
v10=seldata['v10'].data
uv10=pow((u10**2+v10**2),0.5)
#风速=0次数，排除风速等于0的数据造成的误差
cnt0hours=365*24-np.count_nonzero(uv10,axis=0 )
#风速减2.5，把<2.5风速置零。其他为15
uv_2_5=np.where(uv10<2.5,0,15) 
a_count=np.count_nonzero(uv10,axis=0 )
b_count=np.count_nonzero(uv_2_5,axis=0)
#1小时无风次数
nonwind_cnt_arr=a_count-b_count+cnt0hours
cnwfilename='E:\\yy_reading\\nonWind_count_1h_'+year_num+'.nc'#output('输出nc文件位置：')
# 创建一个xarray数据集，记录1h无风次数
ds_nonWind_count_1h = xr.Dataset(
    data_vars={
        'non_wind_count': (['lat', 'lon'], nonwind_cnt_arr)        
    },
    coords={
        'lon': lons,
        'lat': lats
    }
)
ds_nonWind_count_1h.to_netcdf(cnwfilename)

#风速减<5.4置为0
uv_5_4=np.where(uv10<5.4,0,15) 
a_count_tw=np.count_nonzero(uv_2_5,axis=0)
b_count_tw=np.count_nonzero(uv_5_4,axis=0)
tinywind_cnt_arr=a_count_tw-b_count_tw
twfilename='E:\\yy_reading\\tinyWind_count_1h_'+year_num+'.nc'#output('输出nc文件位置：')
# 创建一个xarray数据集，记录1h无风次数
ds_tinyWind_count_1h = xr.Dataset(
    data_vars={
        'non_wind_count': (['lat', 'lon'], tinywind_cnt_arr)        
    },
    coords={
        'lon': lons,
        'lat': lats
    }
)
ds_tinyWind_count_1h.to_netcdf(twfilename)

# 创建一个空的xarray数据集，记录4h连续无风次数
ds_nonWind_count_4h = xr.Dataset(
    data_vars={
        'non_wind_count': (['lat', 'lon'], np.random.rand(len(lats), len(lons)))        
    },
    coords={
        'lon': lons,
        'lat': lats
    }
)
# 创建一个空的xarray数据集，记录10h连续无风次数
ds_nonWind_count_10h=xr.Dataset(
    data_vars={
        'non_wind_count': (['lat', 'lon'], np.random.rand(len(lats), len(lons)))        
    },
    coords={
        'lon': lons,
        'lat': lats
    }
)
# 创建一个空的xarray数据集，记录18h连续无风次数
ds_nonWind_count_18h=xr.Dataset(
    data_vars={
        'non_wind_count': (['lat', 'lon'], np.random.rand(len(lats), len(lons)))        
    },
    coords={
        'lon': lons,
        'lat': lats
    }
)
# 创建一个空的xarray数据集，记录4h连续微风次数
ds_tinyWind_count_4h = xr.Dataset(
    data_vars={
        'tiny_wind_count': (['lat', 'lon'], np.random.rand(len(lats), len(lons)))        
    },
    coords={
        'lon': lons,
        'lat': lats
    }
)
# 创建一个空的xarray数据集，记录10h连续微风次数
ds_tinyWind_count_10h=xr.Dataset(
    data_vars={
        'tiny_wind_count': (['lat', 'lon'], np.random.rand(len(lats), len(lons)))        
    },
    coords={
        'lon': lons,
        'lat': lats
    }
)
# 创建一个空的xarray数据集，记录18h连续微风次数
ds_tinyWind_count_18h=xr.Dataset(
    data_vars={
        'tiny_wind_count': (['lat', 'lon'], np.random.rand(len(lats), len(lons)))        
    },
    coords={
        'lon': lons,
        'lat': lats
    }
)

#依次取每个站点，统计4、10、18小时连续无风
for la in las:
    for lo in los:
        #下面三个变量用于保存连续无风4、10、18小时次数
        cnw_cnt4h=0
        cnw_cnt10h=0
        cnw_cnt18h=0
        #下面三个变量用于连续无风小时数的计数，4、10、18小时
        cnw_hours4=0
        cnw_hours10=0
        cnw_hours18=0

        #下面三个变量用于保存连续无风4、10、18小时次数
        ctw_cnt4h=0
        ctw_cnt10h=0
        ctw_cnt18h=0
        #下面三个变量用于连续无风小时数的计数，4、10、18小时
        ctw_hours4=0
        ctw_hours10=0
        ctw_hours18=0

        #测试新算法 
        print('========start caculating================')
        sel_v= fv.sel(time=slice(year_num+"-01-01T00:00:00",year_num+"-12-31T23:00:00"),latitude=la,longitude=lo)
        the_v=sel_v['v10'].data
        sel_u= f1.sel(time=slice(year_num+"-01-01T00:00:00",year_num+"-12-31T23:00:00"),latitude=la,longitude=lo)
        the_u=sel_u['u10'].data
        the_uv=pow((the_u**2+the_v**2),0.5)
        data={'value':the_uv}
        df = pd.DataFrame(data)

        # 创建rolling对象并计算移动平均
        rolling_cnt = df['value'].rolling(FixedForwardWindowIndexer(window_size=4),step=1,min_periods=4).apply(cnt2_5)
        print(rolling_cnt)
        df1=rolling_cnt.to_frame()
        rolling1= df1['value'].rolling(FixedForwardWindowIndexer(window_size=4),step=4,min_periods=4).apply(del_repeat_count).sum()
        print(f'4h={rolling1}')

        rolling_cnt = df['value'].rolling(FixedForwardWindowIndexer(window_size=10),step=1,min_periods=10).apply(cnt2_5)
        print(rolling_cnt)
        df1=rolling_cnt.to_frame()
        rolling1= df1['value'].rolling(FixedForwardWindowIndexer(window_size=10),step=10,min_periods=10).apply(del_repeat_count).sum()
        print(f'10h={rolling1}')

        rolling_cnt = df['value'].rolling(FixedForwardWindowIndexer(window_size=18),step=1,min_periods=18).apply(cnt2_5)
        print(rolling_cnt)
        df1=rolling_cnt.to_frame()
        rolling1= df1['value'].rolling(FixedForwardWindowIndexer(window_size=18),step=18,min_periods=18).apply(del_repeat_count).sum()
        print(f'10h={rolling1}')
        
        

        for tm in times:
            u= f1.loc[dict(time=tm,latitude=la,longitude=lo)]['u10'].data
            v=fv.loc[dict(time=tm,latitude=la,longitude=lo)]['v10'].data
            uv=pow((u**2+v**2),0.5)
            #print(abs(theuv))
            if uv<2.5: 
               #4、10、18小时连续无风计数器+1                    
               cnw_hours4+=1
               cnw_hours10+=1
               cnw_hours18+=1
            elif uv<=5.4:
               #4、10、18小时连续微风计数器+1                    
               ctw_hours4+=1
               ctw_hours10+=1
               ctw_hours18+=1
            else: 
               #没有连续无风，4、10、18小时连续无风计数器清零                    
               cnw_hours4=0
               cnw_hours10=0
               cnw_hours18=0  
               #没有连续无风，4、10、18小时连续微风计数器清零                    
               ctw_hours4=0
               ctw_hours10=0
               ctw_hours18=0  

            #连续4h无风计数  
            if cnw_hours4>=4:
               cnw_cnt4h+=1
               cnw_hours4=0
            #连续10h无风计数  
            if cnw_hours10>=10:
               cnw_cnt10h+=1
               cnw_hours10=0
            #连续18h无风计数  
            if cnw_hours18>=18:
               cnw_cnt18h+=1
               cnw_hours18=0

            #连续4h微风计数  
            if ctw_hours4>=4:
               ctw_cnt4h+=1
               ctw_hours4=0
            #连续10h无风计数  
            if ctw_hours10>=10:
               ctw_cnt10h+=1
               ctw_hours10=0
            #连续18h无风计数  
            if ctw_hours18>=18:
               ctw_cnt18h+=1
               ctw_hours18=0   

        ds_nonWind_count_4h.loc[dict(lat=la,lon=lo)]=cnw_cnt4h
        ds_nonWind_count_10h.loc[dict(lat=la,lon=lo)]=cnw_cnt10h
        ds_nonWind_count_18h.loc[dict(lat=la,lon=lo)]=cnw_cnt18h

        ds_tinyWind_count_4h.loc[dict(lat=la,lon=lo)]=ctw_cnt4h
        ds_tinyWind_count_10h.loc[dict(lat=la,lon=lo)]=ctw_cnt10h
        ds_tinyWind_count_18h.loc[dict(lat=la,lon=lo)]=ctw_cnt18h

    print(f"纬度：（{la}）无风：cnw_cnt4h={cnw_cnt4h} cnw_cnt10h={cnw_cnt10h} cnw_cnt18h={cnw_cnt18h} 微风： ctw_cnt4h={ctw_cnt4h} ctw_cnt10h={ctw_cnt10h} ctw_cnt18h={ctw_cnt18h}" )
       # filename4h='E:\\yy_reading\\nonWind_count_4h_2015.nc'#output('输出nc文件位置：')
       # ds_nonWind_count_4h.to_netcdf(filename4h)
#无风统计文件输出到文件中                  
filename4h='E:\\yy_reading\\nonWind_count_4h_'+year_num+'.nc'#output('输出nc文件位置：')
filename10h='E:\\yy_reading\\nonWind_count_10h_'+year_num+'.nc'#output('输出nc文件位置：')
filename18h='E:\\yy_reading\\nonWind_count_18h_'+year_num+'.nc'#output('输出nc文件位置：')
ds_nonWind_count_4h.to_netcdf(filename4h)
ds_nonWind_count_10h.to_netcdf(filename10h)
ds_nonWind_count_18h.to_netcdf(filename18h)

#微风风统计文件输出到文件中                  
filename4hctw='E:\\yy_reading\\tinyWind_count_4h_'+year_num+'.nc'#output('输出nc文件位置：')
filename10hctw='E:\\yy_reading\\tinyWind_count_10h_'+year_num+'.nc'#output('输出nc文件位置：')
filename18hctw='E:\\yy_reading\\tinyWind_count_18h_'+year_num+'.nc'#output('输出nc文件位置：')
ds_tinyWind_count_4h.to_netcdf(filename4hctw)
ds_tinyWind_count_10h.to_netcdf(filename10hctw)
ds_tinyWind_count_18h.to_netcdf(filename18hctw)


print("==========计算结束============")

