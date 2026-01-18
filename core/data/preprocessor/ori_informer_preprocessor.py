import warnings
from typing import List
import pandas as pd

warnings.filterwarnings("ignore")
from sklearn.preprocessing import StandardScaler
import numpy as np

from torch.utils.data import DataLoader, TensorDataset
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


# class TimeFeature:
#     def __init__(self):
#         pass
#
#     def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
#         pass
#
#     def __repr__(self):
#         return self.__class__.__name__ + "()"
#
# class SecondOfMinute(TimeFeature):
#     """Minute of hour encoded as value between [-0.5, 0.5]"""
#     def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
#         return index.second / 59.0 - 0.5
#
# class MinuteOfHour(TimeFeature):
#     """Minute of hour encoded as value between [-0.5, 0.5]"""
#     def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
#         return index.minute / 59.0 - 0.5
#
# class HourOfDay(TimeFeature):
#     """Hour of day encoded as value between [-0.5, 0.5]"""
#     def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
#         return index.hour / 23.0 - 0.5
#
# class DayOfWeek(TimeFeature):
#     """Hour of day encoded as value between [-0.5, 0.5]"""
#     def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
#         return index.dayofweek / 6.0 - 0.5
#
# class DayOfMonth(TimeFeature):
#     """Day of month encoded as value between [-0.5, 0.5]"""
#     def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
#         return (index.day - 1) / 30.0 - 0.5
#
# class DayOfYear(TimeFeature):
#     """Day of year encoded as value between [-0.5, 0.5]"""
#     def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
#         return (index.dayofyear - 1) / 365.0 - 0.5
#
# class MonthOfYear(TimeFeature):
#     """Month of year encoded as value between [-0.5, 0.5]"""
#     def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
#         return (index.month - 1) / 11.0 - 0.5
#
# class WeekOfYear(TimeFeature):
#     """Week of year encoded as value between [-0.5, 0.5]"""
#     def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
#         return (index.week - 1) / 52.0 - 0.5

class OriInformerPreprocessor(Dataset):

    def __init__(self,algorithm_name='autoformer',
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
        self.label_len = self.params.data_params['label_len']
        self.pred_len = self.params.data_params['pred_len']

        try:
            self.add_other_area = self.params.data_params['add_other_area']
        except:
            self.add_other_area = False

        self.mask = self.params.data_params['mask']
        self.feature = self.params.data_params['features']
        self.target = self.params.data_params['target']

        self.data_path = os.path.join(PROJECT_DIR,'data/gas_data.csv')




    def process(self,start_date ='',end_date = '',area_code = ''):
        # 数据加载与预处理
        logger.info(f'=====load data=====')

        feature_service = FeatureService()
        logger.info(f'data_path is {area_code}')
        # raw_df = feature_service.fetch_train_data_(area_code=area_code,start_date=start_date,end_date=end_date,time_list=self.augmentation if self.augmentation else [],)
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
            # print(f'nn area_code is {area_code}')
            _df = feature_service.fetch_train_data_(area_code=str(area_code), start_date=start_date, end_date=end_date,
                                                    time_list=self.augmentation if self.augmentation else [], )
            logger.info(f'_df length is {len(_df)}')
            # print(_df)
            df_list.append(_df)

        raw_df = pd.concat(df_list, axis=0)
        # raw_df = raw_df[-730:]
        logger.info(f'raw_df length is {len(raw_df)}')

        #测试数据
        # data_path = os.path.join(PROJECT_DIR,'data/gas_data.csv')
        # raw_df = pd.read_csv(filepath_or_buffer=data_path)

        data = self._preprocess_data(df=raw_df)


        # 数据标准化
        scaler_features,scaler_mask,scaler_target = self._fit_scaler(data=data)

        _X_enc, _X_mask, _Y_dec,_Y_mask,_Y = self._create_dataset(data=data, scaler_features=scaler_features, scaler_mask=scaler_mask,scaler_target=scaler_target)


        train_len = int(len(_X_enc) * (1 - self.val_ratio - self.test_ratio))
        val_len = int(len(_X_enc) * self.val_ratio)


        # train
        train_x_enc, train_x_mask,train_y_dec, train_y_mask,train_y = _X_enc[:train_len], _X_mask[:train_len], _Y_dec[:train_len], _Y_mask[:train_len],_Y[:train_len]

        train_x_enc = torch.tensor(data=train_x_enc, dtype=torch.float32)
        train_x_mask = torch.tensor(data=train_x_mask, dtype=torch.float32)
        train_y_dec = torch.tensor(data=train_y_dec, dtype=torch.float32)
        train_y_mask = torch.tensor(data=train_y_mask, dtype=torch.float32)
        train_y = torch.tensor(data=train_y, dtype=torch.float32)

        # val
        val_x_enc, val_x_mask,val_y_dec,val_y_mask, val_y = _X_enc[train_len:train_len + val_len], _X_mask[train_len:train_len + val_len], _Y_dec[train_len:train_len + val_len],_Y_mask[train_len:train_len + val_len], _Y[train_len:train_len + val_len]

        val_x_enc = torch.tensor(data=val_x_enc, dtype=torch.float32)
        val_x_mask = torch.tensor(data=val_x_mask, dtype=torch.float32)
        val_y_dec = torch.tensor(data=val_y_dec, dtype=torch.float32)
        val_y_mask = torch.tensor(data=val_y_mask, dtype=torch.float32)
        val_y = torch.tensor(data=val_y, dtype=torch.float32)



        # test
        test_x_enc, test_x_mask,test_y_dec,test_y_mask, test_y = _X_enc[train_len + val_len:], _X_mask[train_len + val_len:], _Y_dec[train_len + val_len:], _Y_mask[train_len + val_len:],_Y[train_len + val_len:]

        test_x_enc = torch.tensor(data=test_x_enc, dtype=torch.float32)
        test_x_mask = torch.tensor(data=test_x_mask, dtype=torch.float32)
        test_y_dec = torch.tensor(data=test_y_dec, dtype=torch.float32)
        test_y_mask = torch.tensor(data=test_y_mask, dtype=torch.float32)
        test_y = torch.tensor(data=test_y, dtype=torch.float32)

        test_y = torch.tensor(data=test_y, dtype=torch.float32)

        train_dataset = TensorDataset(train_x_enc, train_x_mask, train_y_dec,train_y_mask,train_y)
        val_dataset = TensorDataset(val_x_enc,val_x_mask, val_y_dec,val_y_mask, val_y)
        test_dataset = TensorDataset(test_x_enc, test_x_mask,test_y_dec,test_y_mask, test_y)


        logger.info(f'train_dataset length is {len(train_dataset)}')
        logger.info(f'val_dataset length is {len(val_dataset)}')
        logger.info(f'test_dataset length is {len(test_dataset)}')

        return train_dataset, \
               val_dataset, \
               test_dataset, \
               scaler_features, \
               scaler_mask, \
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

    def _create_dataset(self, data,scaler_features,scaler_mask,scaler_target):

        # shape : [batch_size,seq_len]

        X_enc = []
        Y_enc = []
        Y = []
        X_mask = []
        Y_mask = []

        for sidx in range(len(data) - self.hist_len - self.pred_len):

            # enc
            x_enc = data.iloc[sidx:sidx + self.hist_len][self.feature]
            x_mask = data.iloc[sidx:sidx + self.hist_len][self.mask]

            # 特征数据标准化
            x_enc = scaler_features.transform(x_enc)
            x_mask = scaler_mask.transform(x_mask)

            # dec
            y_dec = data.iloc[sidx + self.hist_len - self.label_len:sidx + self.hist_len + self.pred_len][self.feature]
            y_mask = data.iloc[sidx + self.hist_len - self.label_len:sidx + self.hist_len + self.pred_len][self.mask]

            # 特征数据标准化

            y_dec = scaler_features.transform(y_dec)
            y_mask = scaler_mask.transform(y_mask)


            # y_output
            y_output = data.iloc[sidx + self.hist_len:sidx + self.hist_len + self.pred_len][self.target]
            # 标签数据标准化
            y_output = scaler_target.transform(y_output)

            X_enc.append(x_enc)
            X_mask.append(x_mask)
            Y_enc.append(y_dec)
            Y_mask.append(y_mask)
            Y.append(y_output)

        return np.array(X_enc), np.array(X_mask), np.array(Y_enc),np.array(Y_mask), np.array(Y)


    # def time_features_from_frequency_str(freq_str: str) -> List[TimeFeature]:
    #     from pandas.tseries import offsets
    #     from pandas.tseries.frequencies import to_offset
    #     """
    #     Returns a list of time features that will be appropriate for the given frequency string.
    #     Parameters
    #     ----------
    #     freq_str
    #         Frequency string of the form [multiple][granularity] such as "12H", "5min", "1D" etc.
    #     """
    #
    #     features_by_offsets = {
    #         offsets.YearEnd: [],
    #         offsets.QuarterEnd: [MonthOfYear],
    #         offsets.MonthEnd: [MonthOfYear],
    #         offsets.Week: [DayOfMonth, WeekOfYear],
    #         offsets.Day: [DayOfWeek, DayOfMonth, DayOfYear],
    #         offsets.BusinessDay: [DayOfWeek, DayOfMonth, DayOfYear],
    #         offsets.Hour: [HourOfDay, DayOfWeek, DayOfMonth, DayOfYear],
    #         offsets.Minute: [
    #             MinuteOfHour,
    #             HourOfDay,
    #             DayOfWeek,
    #             DayOfMonth,
    #             DayOfYear,
    #         ],
    #         offsets.Second: [
    #             SecondOfMinute,
    #             MinuteOfHour,
    #             HourOfDay,
    #             DayOfWeek,
    #             DayOfMonth,
    #             DayOfYear,
    #         ],
    #     }
    #
    #     offset = to_offset(freq_str)
    #
    #     for offset_type, feature_classes in features_by_offsets.items():
    #         if isinstance(offset, offset_type):
    #             return [cls() for cls in feature_classes]
    #
    #     supported_freq_msg = f"""
    #     Unsupported frequency {freq_str}
    #     The following frequencies are supported:
    #         Y   - yearly
    #             alias: A
    #         M   - monthly
    #         W   - weekly
    #         D   - daily
    #         B   - business days
    #         H   - hourly
    #         T   - minutely
    #             alias: min
    #         S   - secondly
    #     """
    #     raise RuntimeError(supported_freq_msg)
    #
    # def time_features(self,dates, timeenc=1, freq='h'):
    #     """
    #     > `time_features` takes in a `dates` dataframe with a 'dates' column and extracts the date down to `freq` where freq can be any of the following if `timeenc` is 0:
    #     > * m - [month]
    #     > * w - [month]
    #     > * d - [month, day, weekday]
    #     > * b - [month, day, weekday]
    #     > * h - [month, day, weekday, hour]
    #     > * t - [month, day, weekday, hour, *minute]
    #     >
    #     > If `timeenc` is 1, a similar, but different list of `freq` values are supported (all encoded between [-0.5 and 0.5]):
    #     > * Q - [month]
    #     > * M - [month]
    #     > * W - [Day of month, week of year]
    #     > * D - [Day of week, day of month, day of year]
    #     > * B - [Day of week, day of month, day of year]
    #     > * H - [Hour of day, day of week, day of month, day of year]
    #     > * T - [Minute of hour*, hour of day, day of week, day of month, day of year]
    #     > * S - [Second of minute, minute of hour, hour of day, day of week, day of month, day of year]
    #
    #     *minute returns a number from 0-3 corresponding to the 15 minute period it falls into.
    #     """
    #     if timeenc == 0:
    #         dates['month'] = dates.date.apply(lambda row: row.month, 1)
    #         dates['day'] = dates.date.apply(lambda row: row.day, 1)
    #         dates['weekday'] = dates.date.apply(lambda row: row.weekday(), 1)
    #         dates['hour'] = dates.date.apply(lambda row: row.hour, 1)
    #         dates['minute'] = dates.date.apply(lambda row: row.minute, 1)
    #         dates['minute'] = dates.minute.map(lambda x: x // 15)
    #         freq_map = {
    #             'y': [], 'm': ['month'], 'w': ['month'], 'd': ['month', 'day', 'weekday'],
    #             'b': ['month', 'day', 'weekday'], 'h': ['month', 'day', 'weekday', 'hour'],
    #             't': ['month', 'day', 'weekday', 'hour', 'minute'],
    #         }
    #         return dates[freq_map[freq.lower()]].values
    #     if timeenc == 1:
    #         dates = pd.to_datetime(dates.date.values)
    #         return np.vstack([feat(dates) for feat in self.time_features_from_frequency_str(freq)]).transpose(1, 0)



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
        scaler_mask = StandardScaler()
        scaler_target = StandardScaler()
        """只使用训练集数据拟合标准化器"""
        train_data = data.iloc[:int(len(data) * (1-self.val_ratio-self.test_ratio)-self.hist_len-self.pred_len)]
        logger.info(f'train_data length is {len(train_data)}')
        scaler_features.fit(train_data[self.feature])
        scaler_mask.fit(train_data[self.mask])
        scaler_target.fit(train_data[self.target])

        return scaler_features,scaler_mask,scaler_target





