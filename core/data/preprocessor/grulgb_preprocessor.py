import warnings

import pandas
import pandas as pd

warnings.filterwarnings("ignore")
from sklearn.preprocessing import StandardScaler
import numpy as np
import random
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

import matplotlib.pyplot as plt

import torch
from torch.utils.data import Dataset

from pathlib import Path
import os

from core.data.feature_service import FeatureService

from utils.logger_util import LoggerUtil
logger = LoggerUtil.get_logger(__name__)

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent.parent

logger.info(f'========PROJECT_DIR  is {PROJECT_DIR}=======')



from utils.config_loader import ConfigLoader


class GruLgbPreprocessor(Dataset):

    def __init__(self,algorithm_name='gru_lgb',
                 ):

        # 不同算法加载不同配置
        self.algorithm_name = algorithm_name
        logger.info(f'self.algorithm_name is {self.algorithm_name}')
        # 算法参数
        logger.info(f'{self.__class__.__name__} start load config')
        self.params = ConfigLoader().load(self.algorithm_name)
        logger.info(f'{self.__class__.__name__} load config over')
        self.augmentation = self.params.data_params['augmentation']
        self.test_ratio = self.params.data_params['test_ratio']
        self.val_ratio = self.params.data_params['val_ratio']
        self.hist_len = self.params.data_params['hist_len']
        self.pred_len = self.params.data_params['pred_len']

        self.feature = self.params.data_params['features']
        self.target = self.params.data_params['target']

        self.data_path = os.path.join(PROJECT_DIR,'data/gas_data.csv')




    def process(self,start_date ='',end_date = '',area_code = ''):
        # 数据加载与预处理
        logger.info(f'=====load data=====')

        feature_service = FeatureService()
        logger.info(f'data_path is {area_code}')
        raw_df = feature_service.fetch_train_data_(area_code=area_code,start_date=start_date,end_date=end_date,time_list=self.augmentation if self.augmentation else [],)
        # print(f'raw_df is {raw_df.head(10)}')
        # 取最近两年数据
        # raw_df = raw_df[-730:]

        #测试数据
        # data_path = os.path.join(PROJECT_DIR,'data/gas_data.csv')
        # raw_df = pd.read_csv(filepath_or_buffer=data_path)

        data = self._preprocess_data(df=raw_df)



        # 数据标准化
        scaler_features,scaler_target = self._fit_scaler(data=data)

        _X, _Y = self._create_dataset(data=data,scaler_features=scaler_features,scaler_target=scaler_target)
        logger.info(f'deal after data length is {len(_X)}')

        train_len = int(len(_X) * (1-self.val_ratio - self.test_ratio))
        val_len = int(len(_X) * self.val_ratio)


        # train
        train_x, train_y = _X[:train_len], _Y[:train_len]


        # 不做数据增强
        train_X = torch.tensor(data=train_x, dtype=torch.float32)
        logger.info(f'train_X is {train_X.shape}')

        train_Y = torch.tensor(data=train_y, dtype=torch.float32)



        # val
        val_x, val_y = _X[train_len:train_len+val_len], _Y[train_len:train_len+val_len]


        # 改验证集同测试集
        # val_x, val_y = _X[690:790], _Y[690:790]



        val_X = torch.tensor(data=val_x, dtype=torch.float32)
        val_Y = torch.tensor(data=val_y, dtype=torch.float32)


        # test
        test_x, test_y = _X[train_len+val_len:], _Y[train_len+val_len:]
        test_X = torch.tensor(data=test_x, dtype=torch.float32)
        test_Y = torch.tensor(data=test_y, dtype=torch.float32)

        # 创建DataLoader
        train_dataset = TensorDataset(train_X, train_Y)
        val_dataset = TensorDataset(val_X, val_Y)
        test_dataset = TensorDataset(test_X, test_Y)

        logger.info(f'train_dataset length is {len(train_dataset)}')
        logger.info(f'val_dataset length is {len(val_dataset)}')
        logger.info(f'test_dataset length is {len(test_dataset)}')



        return (train_X,train_Y,val_X,val_Y,test_X,test_Y),\
            train_dataset, \
               val_dataset, \
               test_dataset, \
               scaler_features, \
               scaler_target

    @staticmethod
    def _add_noise_3d(data, noise_level=0.05):
        """
        对三维数据的第三个维度添加高斯噪声
        Args:
            data (np.ndarray): 输入数据，形状为 (A, B, C)
            noise_level (float): 噪声强度系数
        Returns:
            augmented_data (np.ndarray): 增强后的数据
        """
        noise = np.random.normal(loc=0, scale=noise_level, size=data.shape)
        print(f'noise is {noise}')
        print(f'data is {data}')
        augmented_data = data + noise
        print(f'augmented_data is {augmented_data}')
        return augmented_data

    def _create_dataset(self, data,scaler_features,scaler_target):

        # shape : [batch_size,seq_len]

        X = []
        Y = []

        for sidx in range(len(data) - self.hist_len - self.pred_len):

            y_input = data.iloc[sidx:sidx + self.hist_len][self.feature]

            # 特征数据标准化
            y_input = scaler_features.transform(y_input)
            # print(f'y_input is {y_input}')

            y_output = data.iloc[sidx + self.hist_len:sidx + self.hist_len + self.pred_len][self.target]
            # 标签数据标准化
            # print(f'scaler before y_output is {y_output}')
            y_output = scaler_target.transform(y_output)
            # print(f'scaler after y_output is {y_output}')

            X.append(y_input)
            Y.append(y_output)

        return np.array(X), np.array(Y)

    def _preprocess_data(self, df):

        df[self.feature] = df[self.feature].astype(float)
        for column in self.feature:
            df[column] = df[column].replace([np.inf, -np.inf], 0)
        df[self.target] = df[self.target].astype(float)
        df = df[df[self.target[0]] != 0]
        df = df.dropna()
        df.reset_index(inplace=True)

        return df



    def _fit_scaler(self,data):
        # 数据标准化
        scaler_features = StandardScaler()
        scaler_target = StandardScaler()
        """只使用训练集数据拟合标准化器"""
        train_data = data.iloc[:int(len(data) * (1-self.val_ratio-self.test_ratio)-self.hist_len-self.pred_len)]
        logger.info(f'train_data length is {len(train_data)}')
        scaler_features.fit(train_data[self.feature])
        scaler_target.fit(train_data[self.target])

        return scaler_features,scaler_target








