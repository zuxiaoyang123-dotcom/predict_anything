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


class ESeqseqPreprocessor(Dataset):

    def __init__(self,algorithm_name='eseq2seq',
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


        try:
            self.add_other_area = self.params.data_params['add_other_area']
        except:
            self.add_other_area = False

        self.feature = self.params.data_params['features']
        self.lgb_feature = self.params.data_params['lgb_features']
        self.target = self.params.data_params['target']

        self.data_path = os.path.join(PROJECT_DIR,'data/gas_data.csv')




    def process(self,start_date ='',end_date = '',area_code = ''):
        # 数据加载与预处理
        logger.info(f'=====load data=====')

        feature_service = FeatureService()
        logger.info(f'data_path is {area_code}')
        #raw_df = feature_service.fetch_train_data_(area_code=area_code,start_date=start_date,end_date=end_date,time_list=self.augmentation if self.augmentation else [],)
        # 获取相似区域数据
        data_path = os.path.join(PROJECT_DIR, 'data/simi_ts_area.xlsx')
        map_df = pd.read_excel(io=data_path)
        print(f'map_df is {map_df}')
        try:
            map_code = map_df[map_df['ori_code'] == int(area_code)]['map_code'].values[0]
        except:
            logger.error(f'no find map code')
            map_code = area_code
        print(f'map_code is {map_code}')

        area_code_list = []
        if self.add_other_area:
            area_code_list.append(map_code)
        area_code_list.append(area_code)
        logger.info(f'area_code_list is {area_code_list}')

        df_list = []
        for area_code in area_code_list:
            print(f'nn area_code is {area_code}')
            _df = feature_service.fetch_train_data_(area_code=str(area_code), start_date=start_date, end_date=end_date,
                                                    time_list=self.augmentation if self.augmentation else [], )
            logger.info(f'_df length is {len(_df)}')
            print(_df)
            df_list.append(_df)

        raw_df = pd.concat(df_list, axis=0)
        # raw_df = raw_df[-730:]
        logger.info(f'raw_df length is {len(raw_df)}')


        #测试数据
        # data_path = os.path.join(PROJECT_DIR,'data/gas_data.csv')
        # raw_df = pd.read_csv(filepath_or_buffer=data_path)

        data = self._preprocess_data(df=raw_df)



        # 数据标准化
        scaler_features,scaler_target,scaler_lgb_features = self._fit_scaler(data=data)



        _X, _Y ,_YF = self._create_dataset(data=data,scaler_features=scaler_features,scaler_target=scaler_target,scaler_lgb_features=scaler_lgb_features)
        logger.info(f'deal after data length is {len(_X)}')

        train_len = int(len(_X) * (1-self.val_ratio - self.test_ratio))
        val_len = int(len(_X) * self.val_ratio)


        # train
        train_x, train_y,train_yf = _X[:train_len], _Y[:train_len],_YF[:train_len]


        # 不做数据增强
        train_X = torch.tensor(data=train_x, dtype=torch.float32)
        logger.info(f'train_X is {train_X.shape}')

        train_Y = torch.tensor(data=train_y, dtype=torch.float32)

        train_YF = torch.tensor(data=train_yf, dtype=torch.float32)




        # val
        val_x, val_y,val_yf = _X[train_len:train_len+val_len], _Y[train_len:train_len+val_len],_YF[train_len:train_len+val_len]


        # 改验证集同测试集
        # val_x, val_y = _X[690:790], _Y[690:790]



        val_X = torch.tensor(data=val_x, dtype=torch.float32)
        val_Y = torch.tensor(data=val_y, dtype=torch.float32)
        val_YF = torch.tensor(data=val_yf, dtype=torch.float32)


        # test
        test_x, test_y,test_yf = _X[train_len+val_len:], _Y[train_len+val_len:],_YF[train_len+val_len:]
        test_X = torch.tensor(data=test_x, dtype=torch.float32)
        test_Y = torch.tensor(data=test_y, dtype=torch.float32)
        test_YF = torch.tensor(data=test_yf, dtype=torch.float32)

        # 创建DataLoader
        train_dataset = TensorDataset(train_X, train_Y)
        val_dataset = TensorDataset(val_X, val_Y)
        test_dataset = TensorDataset(test_X, test_Y,test_YF)

        logger.info(f'train_dataset length is {len(train_dataset)}')
        logger.info(f'val_dataset length is {len(val_dataset)}')
        logger.info(f'test_dataset length is {len(test_dataset)}')



        return (train_YF,train_Y,test_YF,test_Y),\
               train_dataset, \
               val_dataset, \
               test_dataset, \
               scaler_features, \
               scaler_target, \
               scaler_lgb_features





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

    def _create_dataset(self, data,scaler_features,scaler_target,scaler_lgb_features):

        # shape : [batch_size,seq_len]

        X = []
        YF = []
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

            yf_output = data.iloc[sidx + self.hist_len:sidx + self.hist_len + self.pred_len][self.lgb_feature]
            yf_output = scaler_lgb_features.transform(yf_output)

            X.append(y_input)
            Y.append(y_output)
            YF.append(yf_output)

        return np.array(X), np.array(Y),np.array(YF)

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
        scaler_lgb_features = StandardScaler()
        """只使用训练集数据拟合标准化器"""
        train_data = data.iloc[:int(len(data) * (1-self.val_ratio-self.test_ratio)-self.hist_len-self.pred_len)]
        logger.info(f'train_data length is {len(train_data)}')
        scaler_features.fit(train_data[self.feature])
        scaler_target.fit(train_data[self.target])
        scaler_lgb_features.fit(train_data[self.lgb_feature])

        return scaler_features,scaler_target,scaler_lgb_features



# class NNPreprocessor(Dataset):
#
#     def __init__(self,algorithm_name='lstm',
#                  ):
#
#         # 不同算法加载不同配置
#         self.algorithm_name = algorithm_name
#         logger.info(f'self.algorithm_name is {self.algorithm_name}')
#         # 算法参数
#         self.params = ConfigLoader().load(self.algorithm_name)
#
#         self.augmentation = self.params.data_params['augmentation']
#         self.test_ratio = self.params.data_params['test_ratio']
#         self.val_ratio = self.params.data_params['val_ratio']
#         self.hist_len = self.params.data_params['hist_len']
#         self.pred_len = self.params.data_params['pred_len']
#
#         self.feature = self.params.data_params['features']
#         self.target = self.params.data_params['target']
#
#         self.data_path = os.path.join(PROJECT_DIR,'data/gas_data.csv')
#
#     def process(self,start_date ='',end_date = '',area_code = ''):
#         # 数据加载与预处理
#         logger.info(f'=====load data=====')
#
#
#         feature_service = FeatureService()
#         logger.info(f'data_path is {area_code}')
#         raw_df = feature_service.fetch_train_data_(area_code=area_code, time_list=self.augmentation if self.augmentation else [])
#
#
#         # 测试数据
#         # data_path = os.path.join(PROJECT_DIR,'data/gas_data.csv')
#         # raw_df = pd.read_csv(filepath_or_buffer=data_path)
#
#
#         # plt.plot(raw_df['dayUsedAvg'].values)
#         # plt.show()
#         # print(f'raw_df is {raw_df.columns}')
#
#         logger.info(f'=====get data=====')
#
#
#         return NNDataset(data=raw_df,
#                          test_ratio=self.test_ratio,
#                          val_ratio=self.val_ratio,
#                          hist_len=self.hist_len,
#                          pred_len=self.pred_len,
#                          mode='val',
#                          feature_cols=self.feature,
#                          target_col=self.target),\
#                NNDataset(data=raw_df,
#                          test_ratio=self.test_ratio,
#                          val_ratio=self.val_ratio,
#                          hist_len=self.hist_len,
#                          pred_len=self.pred_len,
#                          mode='val',
#                          feature_cols=self.feature,
#                          target_col=self.target
#                          ),\
#                NNDataset(data=raw_df,
#                          test_ratio=self.test_ratio,
#                          val_ratio=self.val_ratio,
#                          hist_len=self.hist_len,
#                          pred_len=self.pred_len,
#                          mode='test',
#                          feature_cols=self.feature,
#                          target_col=self.target
#                          ),\
#                NNDataset(data=raw_df,
#                          test_ratio=self.test_ratio,
#                          val_ratio=self.val_ratio,
#                          hist_len=self.hist_len,
#                          pred_len=self.pred_len,
#                          mode='train',
#                          feature_cols=self.feature,
#                          target_col=self.target
#                          ).scaler_features,\
#                NNDataset(data=raw_df,
#                          test_ratio=self.test_ratio,
#                          val_ratio=self.val_ratio,
#                          hist_len=self.hist_len,
#                          pred_len=self.pred_len,
#                          mode='train',
#                          feature_cols=self.feature,
#                          target_col=self.target
#                          ).scaler_target




# class NNDataset(Dataset):
#     def __init__(self,
#                  data = None,
#                  start_time = '',
#                  end_time = '',
#                  test_ratio=0.2,
#                  val_ratio=0.1,
#                  hist_len=60,
#                  pred_len=30,
#                  mode='train',
#                  feature_cols = [],
#                  target_col = []):
#
#
#         self.feature_cols = feature_cols
#         self.target_col = target_col
#
#         self.mode = mode
#
#         self.data = self._preprocess_data(data)
#         # print(f'self.data is {self.data.columns}')
#         # 数据集划分
#         total_len = len(self.data) - hist_len - pred_len
#         # print(f'total_len is {total_len}')
#         test_split = int(total_len * (1 - test_ratio))
#         # print(f'test_split is {test_split}')
#         val_split = int(test_split * (1 - val_ratio))
#         # print(f'val_split is {val_split}')
#
#         if 'train' == self.mode:
#             # print(f'train')
#             self.indices = range(val_split)
#             logger.info(f'train indices is {self.indices}')
#
#         elif 'val' == self.mode:
#             # print(f'val')
#
#             self.indices = range(val_split, test_split)
#             logger.info(f'val indices is {self.indices}')
#         else:
#
#             self.indices = range(test_split, total_len)
#             logger.info(f'test indices is {self.indices}')
#
#         logger.info(f'self.indices length is {len(self.indices)}')
#         # 序列参数
#         self.hist_len = hist_len
#         self.pred_len = pred_len
#
#         # 数据标准化
#         self.scaler_features = StandardScaler()
#         self.scaler_target = StandardScaler()
#         self._fit_scaler()
#
#         self.data_x, self.data_y = self._create_dataset(self.data)
#         # print(f'self.data_x {self.data_x.shape},self.data_y {self.data_y.shape}')
#
#         # self.data_x, self.data_y = self.data_x[:10], self.data_y[:10]
#         # print(f'ori  self.data_x {self.data_x},self.data_y {self.data_y}')
#         # self.data_x, self.data_y =self._shuffle_two_arrays(arr1=self.data_x,arr2=self.data_y)
#         # print(f'shuffled  self.data_x {self.data_x},self.data_y {self.data_y}')
#
#     def __len__(self):
#
#         return len(self.indices)
#
#     def __getitem__(self, idx):
#         #TODO idx类型判断
#
#         print(f'idx is {idx},type is {type(idx)}')
#         # print(f'self.indices[0] is {self.indices[0]}')
#         new_idx = idx + self.indices[0]
#         print(f'self.indices[0] is {self.indices[0]}')
#         x = torch.tensor(data=self.data_x[new_idx], dtype=torch.float32)
#         y = torch.tensor(data=self.data_y[new_idx], dtype=torch.float32)
#         return x, y
#
#     def _shuffle_two_arrays(self,arr1, arr2):
#         combined = list(zip(arr1, arr2))
#         random.shuffle(combined)
#         shuffled_arr1, shuffled_arr2 = zip(*combined)
#         return list(shuffled_arr1), list(shuffled_arr2)
#
#     def _create_dataset(self, data):
#
#         # shape : [batch_size,seq_len]
#
#         X = []
#         Y = []
#         # print(f'data is ',data[data['dayUsedAvg'] == 0].index)
#
#         # plt.plot(data['dayUsedAvg'].values)
#         # plt.show()
#         for sidx in range(len(data) - self.hist_len - self.pred_len):
#
#
#             y_input = data.iloc[sidx:sidx + self.hist_len][self.feature_cols]
#
#             # 特征数据标准化
#             y_input = self.scaler_features.transform(y_input)
#             # print(f'y_input is {y_input}')
#
#             y_output = data.iloc[sidx + self.hist_len:sidx + self.hist_len + self.pred_len][self.target_col]
#             # 标签数据标准化
#             # print(f'scaler before y_output is {y_output}')
#             y_output = self.scaler_target.transform(y_output)
#             # print(f'scaler after y_output is {y_output}')
#
#
#             X.append(y_input)
#             Y.append(y_output)
#
#         return np.array(X), np.array(Y)
#
#     def _preprocess_data(self, df):
#         # """数据清洗与特征工程"""
#         # # 1. 处理缺失值
#         # df = df.interpolate(method='time').fillna(0)
#
#         # # 2. 时间特征
#         # df['hour'] = df['timestamp'].dt.hour
#         # df['weekday'] = df['timestamp'].dt.weekday
#         # df['is_weekend'] = df['weekday'].isin([5,6]).astype(int)
#
#         # # 3. 节假日标记（中国节假日）
#         # cn_holidays = holidays.China()
#         # df['is_holiday'] = df['timestamp'].apply(lambda x: x in cn_holidays).astype(int)
#
#         # # 4. 滞后特征（过去24小时用气量）
#         # df['gas_lag_24h'] = df['gas_usage'].shift(24)
#
#         # 5. 滚动统计量
#         # df['gas_ma_24h'] = df['gas_usage'].rolling(24).mean()
#         # df['gas_std_24h'] = df['gas_usage'].rolling(24).std()
#
#
#         df[self.feature_cols] = df[self.feature_cols].astype(float)
#         df[self.target_col] = df[self.target_col].astype(float)
#         df = df[df[self.target_col[0]] != 0]
#         df.reset_index(inplace=True)
#         # print(f'df is {df.columns}')
#         return df
#
#     def _fit_scaler(self):
#         """只使用训练集数据拟合标准化器"""
#         train_data = self.data.iloc[:int(len(self.data) * 0.7)]
#         self.scaler_features.fit(train_data[self.feature_cols])
#         self.scaler_target.fit(train_data[self.target_col])





