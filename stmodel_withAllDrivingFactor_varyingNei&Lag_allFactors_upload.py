# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd
from osgeo import gdal
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor
from deepforest import CascadeForestRegressor
import os
import joblib
import shutil

class STModel:
    def __init__(self,Yimg,Ximg,Driveimg,time_lag,radius):
        y_im=gdal.Open(Yimg)
        self.y_=y_im.ReadAsArray()
        self.time_lag = time_lag
        self.nei_size = radius*2 + 1
        
        self.row=y_im.RasterYSize  
        self.col=y_im.RasterXSize
        
        self.geotransform = y_im.GetGeoTransform()  ## 存储坐标转换信息
        self.projection = y_im.GetProjection()## 存储坐标信息
        
        band=y_im.GetRasterBand(1)
        self.nondata=band.GetNoDataValue() 

        self.nums_X=len(Ximg) ##获取x图幅数量
        
        self.nums_drive=len(Driveimg)  #获取driver的数量
        
        self.x_=np.zeros((self.nums_X, self.row, self.col))##生成0值的x多维矩阵
        self.d_=np.zeros((self.nums_drive, self.row, self.col))
        
        #获取0值标准化和-1值标准化矩阵
        self.st_zeromats=np.where(self.y_==self.nondata,0,1) ##将nondata统一处理为0
        self.st_negmats=np.where(self.y_==self.nondata,-1,0) ##将nondata统一处理为-1
 
        counts=0
        
        ##生成x的多维矩阵
        for i in Ximg:
            x_im=gdal.Open(i)
            x=x_im.ReadAsArray()
            bands=x_im.GetRasterBand(1)
            nonvalues=bands.GetNoDataValue()
            x_st=np.where(x==nonvalues,0,x)
            self.x_[counts, :, :]=x_st
            counts+=1
        count=0

        ##生成特征因子的多维矩阵
        for i in Driveimg:
            drives=gdal.Open(i)
            dr=drives.ReadAsArray()
            bands=drives.GetRasterBand(1)
            nons=bands.GetNoDataValue()
            dr_st=np.where(dr==nons,0,dr)
            self.d_[count,:,:]=dr_st
            count+=1

    def Cal_NeiMats(self, Xmat):
        radius = int((self.nei_size - 1) / 2)  # 邻域半径
        padding_size = radius  # padding 大小等于邻域半径
        Xmat_padded = np.pad(Xmat, padding_size, mode='constant')
        count = Xmat.shape[0] * Xmat.shape[1]
        resmat = np.zeros((count, self.nei_size, self.nei_size))
        for i in range(padding_size, Xmat.shape[0] + padding_size):
            for j in range(padding_size, Xmat.shape[1] + padding_size):
                neighborhood = Xmat_padded[i - radius:i + radius + 1, j - radius:j + radius + 1]
                resmat[(i - padding_size) * Xmat.shape[1] + (j - padding_size), :, :] = neighborhood
        resmat = resmat.reshape(count, self.nei_size * self.nei_size)
        return resmat
    
    def Cal_DriverMats(self,Xmat):
        #n=5 ################### 邻域大小，基数
        #radius = int((self.nei_size-1)/2)  # 邻域半径
        count=self.row*self.col
        res=np.zeros((count,1,1))
        #z=np.pad(Xmat,((radius,radius),(radius,radius)),'constant',constant_values=(0,0))
        i=1+(Xmat.shape[0]-1)
        j=1+(Xmat.shape[1]-1)
        c=np.lib.stride_tricks.as_strided(Xmat,shape=(i,j,1,1),strides=Xmat.strides+Xmat.strides)
        seq=0
        for col in range(0,self.row):
            for loc in range(0,self.col):
                sp=c[col,loc,:,:]
                res[seq,:,:]=sp
                seq+=1 
        resmat=res.reshape(count,1)
        return resmat
    
    def Get_NeiMats(self):
        counts=self.row*self.col
        res=np.zeros((counts,self.nei_size**2,self.time_lag))
        for i in range(0,self.time_lag):
            tmat=self.x_[i,:,:]
            tmats=self.Cal_NeiMats(tmat)
            res[:,:,i]=tmats
        resmat=res.reshape(counts,self.nei_size**2 * self.time_lag)  
        return resmat
    
    def Get_DriveMats(self):
        counts=self.row*self.col
        res=np.zeros((counts,1,self.nums_drive))
        for i in range (0,self.nums_drive):
            tmat=self.d_[i,:,:]
            tmats=self.Cal_DriverMats(tmat)
            res[:,:,i]=tmats
        resmat=res.reshape(counts,1 * self.nums_drive)  
        return resmat

    ##获取测试数据与训练数据
    def Get_Train(self,X_NeiMats,D_NeiMats):
        y_flatten=self.y_.flatten()
        NonIndex=np.argwhere(y_flatten==self.nondata)
        y_dt=np.delete(y_flatten,np.where(y_flatten==self.nondata))
        a_dt=np.delete(X_NeiMats,NonIndex,0)
        b_dt=np.delete(D_NeiMats,NonIndex,0)
        x_dt=np.hstack((a_dt,b_dt)) ##叠加
        return x_dt,y_dt

    def ANNmodel(self,x_dt,y_dt):
        x_train, x_test, y_train, y_test=train_test_split(x_dt, y_dt, train_size=0.3, random_state=1)
        model=MLPRegressor(hidden_layer_sizes=(10,),activation='relu',solver='adam',max_iter=2000)
        model.fit(x_train,y_train)
        savemodels=r'R:\scientific_research\_ST_demand\_run_model\TrainedML_model\ANNModel.joblib'  ##存放model处
        joblib.dump(model,savemodels)
        #return savemodels
        
    def RFmodel(self,x_dt,y_dt,model_dir,model_nm):
        x_train, x_test, y_train, y_test=train_test_split(x_dt, y_dt, train_size=0.3, random_state=0)
        model=RandomForestRegressor(max_depth=5, random_state=0)
        model.fit(x_train,y_train)
        savemodels = os.path.join(model_dir, model_nm)
        # savemodels=r'R:\scientific_research\_ST_demand\_run_model\TrainedML_model\RFModel.joblib'  ##存放model处
        joblib.dump(model,savemodels)
        # return model
        #return savemodels

    def DFmodel(self,x_dt,y_dt,model_dir,model_nm):
        X_train, X_test, y_train, y_test = train_test_split(x_dt, y_dt, random_state=1)
        model = CascadeForestRegressor(random_state=0, n_estimators = 5, n_jobs = 15)
        model.fit(X_train, y_train)
        savemodels= os.path.join(model_dir,model_nm)
        #savemodels=r'R:\scientific_research\_ST_demand\_run_model\TrainedML_model\DFmodel.joblib'  ##存放model处
        joblib.dump(model,savemodels)
        return model
        #return savemodels
    
    def Models(self,x_dt,y_dt):
        X_train, X_test, y_train, y_test = train_test_split(x_dt, y_dt, random_state=1)
        # print("Training deep forest model")
        # DF_model = CascadeForestRegressor(random_state=1)
        # DF_model.fit(X_train, y_train)
        # save_DF_models=r'R:\scientific_research\_ST_demand\_run_model\TrainedML_modelover\DFmodel.joblib'  ##存放model处
        # joblib.dump(DF_model,save_DF_models)

        print("Training ANN model")
        ANN_model=MLPRegressor(hidden_layer_sizes=(10,10),activation='relu',solver='adam',max_iter=2000)
        ANN_model.fit(X_train,y_train)
        save_ANN_models=r'R:\scientific_research\_ST_demand\_run_model\TrainedML_modelover\ANNModel.joblib'  ##存放model处
        joblib.dump(ANN_model,save_ANN_models)

        print("Training random forest model")
        x_train, x_test, y_train, y_test=train_test_split(x_dt, y_dt, train_size=0.3, random_state=0)
        RF_model=RandomForestRegressor(max_depth=5, random_state=0, n_jobs = 10)
        RF_model.fit(x_train,y_train)
        save_RF_models=r'R:\scientific_research\_ST_demand\_run_model\TrainedML_modelover\RFmodel.joblib'  ##存放model处
        joblib.dump(RF_model,save_RF_models)

    def Model_Predict(self,savemodels,x_dt,y_dt,mats):
        #x_train, x_test, y_train, y_test=train_test_split(x_dt, y_dt, train_size=0.3, random_state=0)
        model=savemodels
        #model=joblib.load(savemodels)
        y_pre=model.predict(x_dt)
        r2=r2_score(y_dt,y_pre)
        res=model.predict(mats)
        rt=res.reshape(self.row, self.col)
        resultmat=rt*self.st_zeromats+self.st_negmats
        return resultmat,r2

    def GetResult(self,savename,resultmat):
        driver = gdal.GetDriverByName("GTiff")
        outdata=driver.Create(savename,self.col,self.row,1, gdal.GDT_Float64)
        outdata.SetProjection( self.projection)
        outdata.SetGeoTransform(self.geotransform)
        outband=outdata.GetRasterBand(1)
        outband.WriteArray(resultmat, 0, 0)
        outband.SetNoDataValue(-1)
        outdata.FlushCache()

if __name__ == "__main__":
    r2score_allGridSize = {}
    for grid_size in range(3, 6):
        root_dir = os.path.join('R:\scientific_research\_ST_demand\_run_model\data_DF','SettlePercent_NoWater_Grid_'+ str(grid_size) + 'km')
        AllUrbanImgs_dir = os.path.join(root_dir,"TrainingIMG_All")
        DriveImgs_dir = os.path.join(root_dir,'DrivingIMG_ALL') ##输入驱动因子图层所在位置
        #AllUrbanImgs_dir = r'I:\Dropbox\_ST_Demand\SettlePercent_NoWater_Grid_2km\TrainingIMG_All' 
        #DriveImgs_dir=r'I:\Dropbox\_ST_Demand\SettlePercent_NoWater_Grid_2km\DrivingIMG_Used'  ##输入驱动因子图层所在位置
        driveimgs=[] ##存放特征因子
        for root, dirs, files in os.walk(DriveImgs_dir):
            for f in files:
                if f.endswith(".tif"):
                    file_names=os.path.join(root,f)
                    driveimgs.append(file_names)
        r2score_all = {}
        for time_lag in range(1, 11):
            for radius in [0,1,2,3,4]:
                nei_size = radius*2 + 1
                TrainingStartYear = 1990
                TrainingEndYear = TrainingStartYear + time_lag
                PredictionEndYear = 2017
                TrainImgNms = ['urbanSettle_' + str(year) + '.tif' for year in range(TrainingStartYear,TrainingEndYear+1)]
                
                # Training model     
                yimgs = os.path.join(AllUrbanImgs_dir,'urbanSettle_' + str(TrainingEndYear) + '.tif')
                ximgs = [os.path.join(AllUrbanImgs_dir,'urbanSettle_' + str(year) + '.tif') for year in range(TrainingStartYear,TrainingEndYear)]
                ximgs.sort()
                wt=STModel(yimgs, ximgs,driveimgs,time_lag, nei_size)
                mats1=wt.Get_NeiMats()
                mats2=wt.Get_DriveMats()
                xmats,ymats=wt.Get_Train(mats1,mats2)
                model_dir = AllUrbanImgs_dir.replace('TrainingIMG_All','TrainedML_model')
                model_name = 'MfModel_' + 'Lag'+str(time_lag) + '_' + 'Nei' + str(nei_size)
                DFmodel = wt.DFmodel(xmats, ymats,model_dir,model_name)

                # specify the out fold for roll prediction
                outPredictFld = "Roll_Prediction_allFactor_MF"  + '_' + 'Lag'+str(time_lag) + '_' + 'Nei' + str(nei_size) + "_" + str(TrainingStartYear) + "_" + str(TrainingEndYear) + "_" + str(PredictionEndYear)
                roll_predict_dir = AllUrbanImgs_dir.replace('TrainingIMG_All', outPredictFld)
                if os.path.exists(roll_predict_dir):
                    shutil.rmtree(roll_predict_dir)
                os.mkdir(roll_predict_dir)
                for img_nm in TrainImgNms:
                    img_path = os.path.join(AllUrbanImgs_dir,img_nm)
                    shutil.copy2(img_path,roll_predict_dir)
                r2score={}
                
                # prediction
                for predict_year in range(TrainingEndYear,PredictionEndYear+1):
                    yimg = os.path.join(AllUrbanImgs_dir,'urbanSettle_' + str(predict_year) + '.tif')
                    ximg = [os.path.join(roll_predict_dir,'urbanSettle_' + str(year) + '.tif') for year in range(predict_year - time_lag,predict_year)]
                    ximg.sort()
                    savefile = os.path.join(roll_predict_dir,'urbanSettle_' + str(predict_year) + '.tif')
                    ws=STModel(yimg, ximg, driveimgs,time_lag, nei_size)
                    mat1=ws.Get_NeiMats()
                    mat2=ws.Get_DriveMats()
                    stmat=np.hstack((mat1,mat2))
                    xmat,ymat=ws.Get_Train(mat1,mat2)
                    #savemodels=r'I:\Dropbox\_ST_Demand\TrainedML_model\gcmodel.joblib'
                    res,r2=ws.Model_Predict(DFmodel,xmat, ymat,stmat)
                    #adjusted_r2 = 1 - (1 - r2) * (num_samples - 1) / (num_samples - num_features - 1)
                    ws.GetResult(savefile, res)
                    print("r2: ",r2)
                    r2score[str(predict_year)] = r2
                    # print("Adjusted R2:", adjusted_r2)
                    # r2score[str(predict_year)] = adjusted_r2
                print('r2score: ',r2score)
                r2score_all['Lag'+str(time_lag) + '_' + 'Nei' + str(nei_size)] = r2score
        r2score_allGridSize['GridSize_' + str(grid_size) + 'km'] = r2score_all
        r2_pd_grid = pd.DataFrame(r2score_all)
        r2_pd_grid.to_csv(os.path.join(root_dir,"Accuracy_allFactorMF.csv"))
        
    r2_pd = pd.concat({k: pd.DataFrame(v) for k, v in r2score_allGridSize.items()})
    Accuracy_dir = r'R:\scientific_research\_ST_demand\_run_model\Accuracy_MF'
    Accuracy_name = 'Accuracy_r2_allFactor_MF_' + str(TrainingStartYear) + "_" + str(TrainingEndYear) + "_" + str(PredictionEndYear) + '.csv'
    r2_pd.to_csv(os.path.join(Accuracy_dir,Accuracy_name))