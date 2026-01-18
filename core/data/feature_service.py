"""
Feature engineering service for gas prediction system
Handles all feature generation and transformation logic
"""
import logging
import math
import os
import statistics
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
PROJECT_DIR = os.path.join(PROJECT_DIR, '')
print(f'========PROJECT_DIR  is {PROJECT_DIR}=======')
sys.path.append(PROJECT_DIR)

# import logging
import pandas as pd
import numpy as np
from statsmodels.tsa.seasonal import STL
from typing import Optional, Union, Tuple
from lunarcalendar import Solar
from sklearn.preprocessing import MinMaxScaler
from utils.logger_util import LoggerUtil  # 确保使用新的工具类
# import logging
from core.data.data_service import DataService

import yaml  # 新增yaml库导入


class FeatureService:
    def __init__(self):
        if __name__ == "__main__":
            # 删除旧日志器相关代码
            self.logger = LoggerUtil.get_logger(__name__)
        else:
            self.logger = LoggerUtil.get_logger(__name__)
                # 新增配置加载逻辑
        self.config = self._load_feature_config()
        self.TIME_FEATURE_LIST = self.config.get('time_features', [])
        self.TARGET_FEATURE_LIST = self.config.get('target_feature_list', [])
        self.TARGET_DAYS = self.config.get('TARGET_DAYS', 30)
        self.SOURSE_DAYS = self.config.get('SOURSE_DAYS', 60)
        self.DIST_HEATING_SEASON = self.config.get('dist_heating_seasons', False)
        self.FURTHER_FEATURE_LIST = self.TIME_FEATURE_LIST + ['holiday','weather','tempHigh', 'tempLow', 'tempAvg']
        self.REDUCE_EXCLUDE_COLS = ['time']+self.TARGET_FEATURE_LIST+self.TIME_FEATURE_LIST + \
                ["holiday","weather","tempHigh", "tempLow", "tempAvg"]
        
        try:
            # 读取 weather_code.csv 文件，指定编码格式
            weather_df = pd.read_csv(str(Path(__file__).parent / 'weather_code.csv'), encoding='gbk')
                # 构建 weather_mapping 字典
            self.weather_mapping = dict(zip(weather_df['weather'], weather_df['code']))
        except FileNotFoundError:
            self.logger.error("未找到 weather_code.csv 文件，请检查文件路径。")
        except KeyError:
            self.logger.error("weather_code.csv 文件中缺少 'weather' 或 'code' 列，请检查文件内容。")
        except UnicodeDecodeError:
            self.logger.error("读取 weather_code.csv 文件时编码错误，请检查文件编码格式。")
    def process_time_features(self, df,features,season_calculation=0):
        """Process all time-related features"""
        try:
            if 'time' not in df.columns:
                raise ValueError("Dataframe missing 'time' column")

            df['time'] = pd.to_datetime(df['time'])
            time_series = df['time']

            # Basic time features
            if 'day_of_year' in features:
                df['day_of_year'] = time_series.dt.dayofyear

            if 'week_of_year' in features:
                df['week_of_year'] = time_series.dt.isocalendar().week
            if 'quarter' in features:
                df['quarter'] = time_series.dt.quarter
            if 'is_leap_year' in features:
                df['is_leap_year'] = time_series.dt.is_leap_year

            # Month start/end
            if 'is_month_start' in features:
                df['is_month_start'] = time_series.dt.is_month_start
            if 'is_month_end' in features:
                df['is_month_end'] = time_series.dt.is_month_end

            # Season calculation
            seasons = [
                (time_series.dt.month%12 + 3)//3,
                (time_series.dt.month + 2)//3
            ]
            if 'season' in features:
                df['season'] = seasons[0] if season_calculation else seasons[1]

            # Season start/end
            if 'is_season_start' in features:
                df['is_season_start'] = df['season'].ne(df['season'].shift())
            if 'is_season_end' in features:
                df['is_season_end'] = df['season'].ne(df['season'].shift(-1))

            # Year start/end
            if 'is_year_start' in features:
                df['is_year_start'] = time_series.dt.is_year_start
            if 'is_year_end' in features:
                df['is_year_end'] = time_series.dt.is_year_end

            # Weekend flag
            if 'is_weekend' in features:
                df['is_weekend'] = time_series.dt.weekday >= 5

            # Lunar date if configured

            if 'lunar_date' in features:
                df['lunar_date'] = time_series.apply(lambda x: self._lunar_encoding2(x))
            #if 'lunar_year' in features or 'lunar_month' in features or 'lunar_day' in features:
            lunar_data = df['time'].apply(lambda x: self._lunar_encoding(x))
            if 'lunar_year' in features:
                df['lunar_year'] = lunar_data.apply(lambda x: x[0])
            if 'lunar_month' in features:
                df['lunar_month'] = lunar_data.apply(lambda x: x[1])
            if 'lunar_month_sin' in features:
                df['lunar_month_sin'] = lunar_data.apply(lambda x: np.sin(2 * np.pi * x[1]/12))
            if 'lunar_month_cos' in features:
                df['lunar_month_cos'] = lunar_data.apply(lambda x: np.cos(2 * np.pi * x[1]/12))

            if 'lunar_day' in features:
                df['lunar_day'] = lunar_data.apply(lambda x: x[2])
            if 'lunar_day_sin'  in features:
                df['lunar_day_sin'] = np.sin(2 * np.pi * lunar_data.apply(lambda x: x[2])/30)
            if 'lunar_day_cos' in features:
                df['lunar_day_cos'] = np.cos(2 * np.pi * lunar_data.apply(lambda x: x[2])/30)

            if 'weekday' in features:
                df['weekday'] = time_series.dt.weekday
            if 'week_sin' in features:
                df['week_sin'] = np.sin(2 * np.pi * time_series.dt.weekday/7)
            if 'week_cos' in features:
                df['week_cos'] = np.cos(2 * np.pi * time_series.dt.weekday/7)
            # Add cyclical encoding
            if 'month_sin' in features:
                df['month_sin'] = np.sin(2 * np.pi * time_series.dt.month/12)
            if 'month_cos' in features:
                df['month_cos'] = np.cos(2 * np.pi * time_series.dt.month/12)
            if 'dayofyear_sin' in features:
                df['dayofyear_sin'] = np.sin(2 * np.pi * time_series.dt.dayofyear/365.25)
            if 'dayofyear_cos' in features:
                df['dayofyear_cos'] = np.cos(2 * np.pi * time_series.dt.dayofyear/365.25)
            if 'dayofyear_sin_120' in features:
                df['dayofyear_sin_120'] = np.sin(2 * np.pi * time_series.dt.dayofyear/120)
            if 'dayofyear_cos_120' in features:
                df['dayofyear_cos_120'] = np.cos(2 * np.pi * time_series.dt.dayofyear/120)
            return df

        except Exception as e:
            logger.error(f"Time feature processing failed: {str(e)}", exc_info=True)
            raise

    def _lunar_encoding(self, dt):
        """Convert solar date to lunar date encoding"""
        try:
            from lunarcalendar import Converter  # 添加缺失的导入
            solar_date = Solar.from_date(dt)
            lunar = Converter.Solar2Lunar(solar_date)
            return (lunar.year, lunar.month, lunar.day)  # 直接返回三元组
        except Exception as e:
            self.logger.error(f"农历转换失败 日期[{dt}]：{str(e)}")
            return (0, 0, 0)  # 统一返回三元组

    def _lunar_encoding2(self, dt):
        """Convert solar date to lunar date encoding"""
        try:
            # Convert solar date to lunar date using correct lunarcalendar method
            from lunarcalendar import Converter
            solar_date = Solar.from_date(dt)
            lunar = Converter.Solar2Lunar(solar_date)
        except (AttributeError, ValueError, TypeError) as e:
            self.logger.error(f"农历转换参数错误 日期[{dt}]：{type(e).__name__} - {str(e)}")
            return 0
        except Exception as e:
            self.logger.error(f"农历转换系统错误: {type(e).__name__} - {str(e)}", exc_info=True)
            return 0
        lunar_date = f'{lunar.year}-{lunar.month}-{lunar.day}'
        #self.logger.info(f"成功转换农历日期: {lunar_date}")  # 修改log为info
        return lunar.month * 100 + lunar.day


    def normalize_features(self, df, exclude_cols=None):
        """Normalize all numeric features except excluded columns"""
        exclude_cols = exclude_cols or ['time']
        numeric_cols = [
            col for col in df.select_dtypes(include=['number']).columns
            if col not in exclude_cols
        ]
        
        if not numeric_cols:
            return df
            
        scaler = MinMaxScaler()
        df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
        self.logger.info(f"normalize_features: {numeric_cols}")
        return df


    # 新增处理假日独热编码的方法
    def process_holiday_encoding(self,sorted_df):

        holiday_mapping = {
            '非节日': 0,
            '元旦': 1,
            '春节': 2,
            '清明': 3,
            '劳动节': 4,
            '端午': 5,
            '国庆节': 6,
            '中秋节': 7,
            '补班': 8
        }
        # print(sorted_df['holiday'])

        # 创建分类类型确保包含所有类别
        sorted_df['holiday'] = pd.Categorical(
            sorted_df['holiday'],
            categories=holiday_mapping.keys()
        )

        # 删除第一个类别（减少共线性）
        dummy_df = pd.get_dummies(
            sorted_df['holiday'],
            prefix='holiday',
            drop_first=False
        )
        # print(dummy_df)


        sorted_df = pd.concat([sorted_df,dummy_df],axis=1)



        # 原来的

        sorted_df['holiday'] = sorted_df['holiday'].map(holiday_mapping)

        return sorted_df

    # 新增处理假日独热编码的方法
    def process_tempera_encoding(self, sorted_df):


        tempera_mapping = {
            'holt': 5,
            'warm': 4,
            'mild': 3,
            'cool': 2,
            'cold': 1,
            'extreme_cold': 0
        }

        sorted_df['temp_segment'] = sorted_df['temp_segment'].map(tempera_mapping)

        # labels = ['extreme_cold','cold','cool','mild','warm','holt']
        # # 有序分类建议用OrdinalEncoder
        # from sklearn.preprocessing import OrdinalEncoder
        # encoder = OrdinalEncoder(categories=[labels])
        # sorted_df['temp_segment'] = encoder.fit_transform(sorted_df[['temp_segment']])

        return sorted_df

    def process_weather_encoding(self, sorted_df):



        def deal_weather(_weather):
            if '晴' in _weather:
                return '晴'
            elif '阴' in _weather:
                return '阴'
            elif '雨' in _weather:
                return '雨'
            elif '雪' in _weather:
                return '雪'
            else:
                return '雾'

        # 对天气列进行编码
        sorted_df['weather_sample'] = sorted_df['weather'].apply(lambda x:deal_weather(_weather=x))

        # 创建分类类型确保包含所有类别
        sorted_df['weather_sample'] = pd.Categorical(
            sorted_df['weather_sample'],
            categories=['晴','阴','雨','雪','雾']
        )


        # 删除第一个类别（减少共线性）
        dummy_df = pd.get_dummies(
            sorted_df['weather_sample'],
            prefix='weather',
            drop_first=False
        )
        # print(dummy_df)

        sorted_df = pd.concat([sorted_df, dummy_df], axis=1)
        # print(f'ori weather df is \n{sorted_df} ')
        # 原来的
        sorted_df['weather'] = sorted_df['weather'].map(self.weather_mapping)
        # print(f'weather df is \n{sorted_df} ')

        return sorted_df



    def process_sum_encoding(self, df, sum_col='GasCump', cols=['civiGasCump', 'indusGasCump', 'comeGasCump', 'pubWelfGasCump']):
        # 检查 cols 中的列是否都存在于 df 中
        missing_cols = [col for col in cols if col not in df.columns]
        if missing_cols:
            self.logger.warning(f"DataFrame 中缺少以下列: {missing_cols}，无法进行求和操作")
            return df
        # 对 cols 列进行求和，并将结果存储在 sum_col 列中
        df[sum_col] = df[cols].sum(axis=1)
        self.logger.info(f"成功对 {cols} 列求和，结果存储在 {sum_col} 列中")
        return df

    def calculate_temp_std(self, df, temp_cols = ['tempHigh', 'tempLow', 'tempAvg'],windows=[3,7,14,30,60]):
        self.logger.info(f"温度标准差: {temp_cols}")
        for window in windows:
            for col in temp_cols:
                df[f'{col}_std_{window}'] = df[col].rolling(window=window).std()
                df[f'{col}_std_{window}'] = df[f'{col}_std_{window}'].fillna(0)
        return df
    def further_encoding(self, df, days=30, cols=['holiday']):
        """
        生成未来特征列
        
        :param df: 输入的DataFrame
        :param days: 生成未来特征的天数，默认30天
        :param cols: 需要生成未来特征的列名列表，默认['holiday']
        :return: 添加了未来特征列的DataFrame
        """
        if not isinstance(df, pd.DataFrame):
            self.logger.error("输入的df不是pandas.DataFrame类型，请检查输入。")
            return df

        if not cols:
            self.logger.warning("未指定需要生成未来特征的列，返回原始DataFrame")
            return df

        try:
            for col in cols:
                if col not in df.columns:
                    self.logger.warning(f"DataFrame中缺少{col}列，跳过该列的未来特征生成")
                    continue

                #for n in range(1, days + 1):
                n = 30
                new_col = f'{col}{n}'
                df[new_col] = df[col].shift(-n)
                    # 处理边界情况，用0填充NaN值
                df[new_col] = df[new_col].fillna(0)

            self.logger.info(f"成功生成{days}天的未来特征列: {cols}")
            self.logger.info(f"成功生成{days}天的未来特征列: {df.columns}")
            return df

        except Exception as e:
            self.logger.error(f"生成未来特征列时发生错误: {str(e)}", exc_info=True)
            raise

    def calculate_fft_features(self, df, target_cols, 
                            windows=[30], freq_indices=[1,2,3,4,5]):
        """
        多频率分量FFT特征生成
        :param freq_indices: 提取的FFT频率索引列表
        """
        try:
            from scipy.fft import fft
            import numpy as np

            for col in target_cols:
                if col not in df.columns or not np.issubdtype(df[col].dtype, np.number):
                    continue

                vals = df[col].values
                n = len(vals)

                for window in windows:
                    max_freq_idx = window // 2
                    valid_indices = [idx for idx in freq_indices if idx <= max_freq_idx]
                    
                    # 批量计算所有有效频率索引
                    result_dict = {idx: np.full(n, np.nan) for idx in valid_indices}
                    
                    for i in range(window, n+1):
                        segment = vals[i-window:i]
                        fft_res = fft(segment)
                        
                        for idx in valid_indices:
                            amp = np.abs(fft_res[idx]) * 2 / window
                            result_dict[idx][i-1] = amp

                    # 生成特征列
                    for idx in valid_indices:
                        new_col = f'{col}_fft_{window}_f{idx}'
                        # 修改此处NaN处理方式
                        df[new_col] = np.nan_to_num(result_dict[idx], nan=0.0)
            self.logger.info(f"多频FFT正常完成: {target_cols} 窗口周期: {windows} 频率索引: {freq_indices}")
            return df
        except Exception as e:
            self.logger.error(f"多频FFT异常: {str(e)}", exc_info=True)
            return df


    def inter_feature(self,df):
        df['hdd_dayofyear_sin_120'] = df['hdd'] * df['dayofyear_sin_120']
        df['hdd_is_weekend'] = df['hdd'] * df['is_weekend']
        df['hdd_week_of_year'] = df['hdd'] * df['week_of_year']
        df['hdd_inter_lag_1'] = df['hdd'] * df['lag_1']
        df['hdd_consecutive_cold'] = df['hdd'] * df['consecutive_cold']
        df['hdd_tempLow'] = df['hdd'] * df['tempLow']

        return df


    def calculate_gas_ratio(self, df, gas_cols,windows=[3,7,14,30]):
        
        if not gas_cols:
            self.logger.warning("未找到有效用气量列，跳过环比计算")
            return df

        self.logger.info(f"用气环比计算列: {gas_cols} 窗口周期: {windows}")
        try:
            for window in windows:
                for col in gas_cols:
                    try:
                        if len(df) < window:
                            self.logger.warning(f"数据长度不足{window}，无法计算{col}_ratio_{window}")
                            continue
                        
                        new_col = f'{col}_ratio_{window}'
                        df[new_col] = df[col].pct_change(periods=window)
                        # 替换无效值为0
                        df[new_col] = np.where(np.isinf(df[new_col]) | df[new_col].isna(), 0, df[new_col])
                        
                        # 数据有效性验证
                        invalid_count = df[new_col].isna().sum()
                        if invalid_count > 0:
                            self.logger.warning(f"{new_col}列中发现{invalid_count}个无效值")
                        
                    except Exception as calc_error:
                        self.logger.error(f"计算{col}环比时发生错误: {str(calc_error)}", exc_info=True)
        except Exception as e:
            self.logger.error(f"用气环比计算失败: {str(e)}", exc_info=True)
            raise
        return df
    def reduce_dimension(self, df, n, exclude_cols=None):
        """
        对 DataFrame 进行降维，使用 PCA 方法将维度降低到 n 个维度。

        :param df: 输入的 DataFrame
        :param n: 降维后的维度数
        :param exclude_cols: 需要排除的列名列表，默认为 None
        :return: 降维后的 DataFrame
        """
        if not isinstance(df, pd.DataFrame):
            self.logger.error("输入的 df 不是 pandas.DataFrame 类型，请检查输入。")
            return df
        
        #exclude_cols = exclude_cols or ['time']
        # 筛选出需要降维的数值列
        numeric_cols = [
            col for col in df.select_dtypes(include=['number']).columns
            if col not in exclude_cols
        ]

        if not numeric_cols:
            self.logger.warning("没有可用于降维的数值列，返回原始 DataFrame")
            return df

        # 提取需要降维的数据


        data_to_reduce = df[numeric_cols]
        data_to_reduce = data_to_reduce.fillna(value=0)
        # print(f'data_to_reduce is {data_to_reduce.columns}')
        # 初始化 PCA 模型
        from sklearn.decomposition import PCA  # 确保导入 PCA
        pca = PCA(n_components=n)

        # 进行降维
        reduced_data = pca.fit_transform(data_to_reduce)

        # 创建降维后的数据的 DataFrame
        reduced_df = pd.DataFrame(reduced_data, columns=[f'PC_{i+1}' for i in range(n)])

        # 合并排除的列和降维后的数据
        result_df = pd.concat([df[exclude_cols], reduced_df], axis=1)

        self.logger.info(f"成功将数据从 {len(numeric_cols)} 维降维到 {n} 维")
        return result_df


    def generate_synthetic_ts(self,
        y: Union[np.ndarray, pd.Series],
        period: int,
        n_samples: int = 1,
        log_transform: bool = False,
        block_length: Optional[int] = None,
        **stl_kwargs
    ) -> Tuple[Union[np.ndarray, list], dict]:
        """
        基于STL分解和Bootstrap生成合成时间序列

        Args:
            y (np.ndarray/pd.Series): 原始时间序列数据
            period (int): STL分解的周期参数
            n_samples (int): 生成合成序列的数量，默认为1
            log_transform (bool): 是否对数据进行对数变换（处理可乘性季节效应）
            bootstrap_method (str): 残差重采样方法 ('simple'或'block')
            block_length (int): 块状Bootstrap的块长度（仅当bootstrap_method='block'时有效）
            **stl_kwargs: 传递给STL分解的额外参数（如seasonal, trend等）

        Returns:
            synthetic_series (np.ndarray/list): 合成时间序列（n_samples>1时返回列表）
            decomposition (dict): STL分解结果（trend, seasonal, resid）

        Raises:
            ValueError: 输入参数不合法时抛出异常
        """
        # 参数校验
        if not isinstance(y, (np.ndarray, pd.Series)):
            raise ValueError("输入y必须是numpy数组或pandas Series")
        if len(y) < 2 * period:
            raise ValueError(f"序列长度{len(y)}不足以支持周期参数{period}")


        # 可选对数变换
        original_y = y.copy()
        if log_transform:
            if np.any(y <= 0):
                raise ValueError("序列包含非正值时不能使用对数变换")
            y = np.log(y)

        # STL分解
        try:
            stl = STL(y, period=period, **stl_kwargs)
            res = stl.fit()
        except Exception as e:
            raise RuntimeError(f"STL分解失败: {str(e)}")

        # 残差重采样（已移除block方法）
        residuals = res.resid
        new_residuals = [np.random.choice(residuals, size=len(y), replace=True) 
                        for _ in range(n_samples)]

        # 生成合成序列
        synthetic_series = []
        for residual in new_residuals:
            synth = res.trend + res.seasonal + residual
            if log_transform:
                synth = np.exp(synth)
            synthetic_series.append(synth)

        # 格式化输出
        decomposition = {
            'trend': res.trend,
            'seasonal': res.seasonal,
            'resid': res.resid
        }
        return synthetic_series if n_samples > 1 else synthetic_series[0], decomposition



    def stl_dec(self,df):
        data = df['actDayCivilUsedAvg'].values
        stl = STL(data, period=120)
        res = stl.fit()
        _trend = res.trend
        _seasonal = res.seasonal
        _resid = res.resid

        df['actDayCivilUsedAvg_trend'] = _trend
        df['actDayCivilUsedAvg_seasonal'] = _seasonal
        df['actDayCivilUsedAvg_resid'] = _resid

        return df


    def create_rele_model(self, df, area_code, targets=None):

        if targets is None:
            targets = ['tempHigh', 'tempLow', 'tempAvg']

        import lightgbm as lgb
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import mean_absolute_percentage_error

        feature_list = ['actDayCivilUsedAvg', 'holiday_中秋节', 'holiday_元旦', 'holiday_劳动节', 'holiday_国庆节',
                        'holiday_春节', 'holiday_清明', 'holiday_端午', 'holiday_补班', 'holiday_非节日', 'weather_晴',
                        'weather_阴', 'weather_雨', 'weather_雪', 'weather_雾', 'week_of_year', 'season', 'is_weekend']

        for target in targets:

            X = df[feature_list]
            y = df[target]

            # 3. 划分训练集、验证集、测试集
            _X_train, X_test, _y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, shuffle=False
            )
            X_train, X_val, y_train, y_val = train_test_split(
                _X_train, _y_train, test_size=0.2, random_state=42, shuffle=True
            )

            print(f'train data length is {len(X_train)}')
            print(f'val data length is {len(X_val)}')
            print(f'test data length is {len(X_test)}')

            # 4. 创建LightGBM数据集
            train_data = lgb.Dataset(X_train, label=y_train)
            val_data = lgb.Dataset(X_val, label=y_val)


            # 5. 设置模型参数
            params = {
                'objective': 'regression',  # 回归任务
                'metric': 'l2',  # 使用MSE作为评估指标
                'boosting_type': 'gbdt',  # 梯度提升决策树
                'num_leaves': 31,  # 叶子节点数
                'learning_rate': 0.05,  # 学习率
                'feature_fraction': 0.9,  # 特征采样比例
                'bagging_fraction': 0.8,  # 数据采样比例
                'bagging_freq': 5,  # 每5次迭代执行bagging
                'verbose': -1  # 不输出训练过程
            }

            # 6. 训练模型
            model = lgb.train(params,
                              train_data,
                              num_boost_round=1000,
                              valid_sets=[val_data],
                              callbacks=[
                                  lgb.early_stopping(stopping_rounds=50),  # 早停法
                                  lgb.log_evaluation(period=100)  # 每100轮输出一次
                              ])

            import joblib
            model_path = os.path.join(PROJECT_DIR,f'models/{area_code}_{target}_model.pkl')

            joblib.dump(model, filename=model_path)
            self.logger.info(f'save rele model:{model_path}')
            model = joblib.load(filename=model_path)
            # 7. 模型预测
            y_pred = model.predict(X_test, num_iteration=model.best_iteration)

            # 8. 评估模型
            mape = mean_absolute_percentage_error(y_true=y_test, y_pred=y_pred)


            test_df = y_test.to_frame()
            test_df['预测值'] = y_pred

            self.logger.info(f"MAPE: {mape:.4f}")

    def use_rele_model(self, df, area_code, targets=None):
        import joblib
        y_pres = []
        for target in targets:

            model_path = os.path.join(PROJECT_DIR, f'models/{area_code}_{target}_model.pkl')
            model = joblib.load(filename=model_path)
            feature_list = ['actDayCivilUsedAvg', 'holiday_中秋节', 'holiday_元旦', 'holiday_劳动节', 'holiday_国庆节',
                            'holiday_春节', 'holiday_清明', 'holiday_端午', 'holiday_补班', 'holiday_非节日', 'weather_晴',
                            'weather_阴', 'weather_雨', 'weather_雪', 'weather_雾', 'week_of_year', 'season', 'is_weekend']
            features = df[feature_list]
            # 7. 模型预测

            y_pred = model.predict(features, num_iteration=model.best_iteration)
            y_pres.append(y_pred)
        return y_pres

    # def Sample_expansion(self, df, time_list=['2024']):
    #     """
    #     按年份整块复制扩充样本数据
    #     :param df: 原始数据框（必须包含'time'列）
    #     :param time_list: 需要扩充的年份列表（如['2023','2024']）
    #     :return: 扩充后的数据框
    #     """
    #     # 检查time列存在性
    #     if 'time' not in df.columns:
    #         raise ValueError("DataFrame必须包含'time'列")
    #     if not time_list:
    #         return df
    #     # 转换时间格式并排序
    #     df = df.copy()
    #     df['time'] = pd.to_datetime(df['time'])
    #     df = df.sort_values('time').reset_index(drop=True)
    #
    #     # 创建年度数据块
    #     expanded_blocks = []
    #
    #     # 按年份分组处理
    #     for year, year_df in df.groupby(df['time'].dt.year):
    #
    #         # 检查是否需要复制当前年份
    #         for copy_count in range(time_list.count(str(year))):  # 修改循环变量名
    #             copied_df = year_df.copy()
    #             # 对所有目标特征列进行处理
    #             for target_col in self.TARGET_FEATURE_LIST:
    #                 # 修复参数传递方式
    #                 synthetic_data, _ = self.generate_synthetic_ts(
    #                     y=np.concatenate([copied_df[target_col].values, copied_df[target_col].values]),
    #                     period=len(copied_df),
    #                     n_samples=1,
    #                 	log_transform=False,
    #                     # 移除block_length参数
    #                 )
    #                 copied_df[target_col] = synthetic_data[-len(copied_df):]  # 确保截取正确长度
    #
    #             expanded_blocks.append(copied_df)
    #
    #             self.logger.info(f"已生成{year}年第{copy_count+1}次复制（{len(year_df)}条）")  # 使用正确的变量名
    #
    #         # 先扩充，后添加原始年份数据
    #         expanded_blocks.append(year_df)
    #     # 合并所有数据块
    #     expanded_df = pd.concat(expanded_blocks)
    #
    #     # 重置索引（不重新排序）
    #     expanded_df = expanded_df.reset_index(drop=True)
    #     self.logger.info(f"数据扩充完成，总条数：{len(expanded_df)}（原始：{len(df)}）")
    #     return expanded_df




    def add_gaussian_noise(self,data, sigma=0.15):
        """
        为多变量时序添加高斯噪声
        Args:
            data: [timesteps, features] 原始数据
            sigma: 噪声标准差（建议根据数据范围调整）
        Returns:
            augmented_data: 增强后的数据
        """
        noise = np.random.normal(0, sigma, data.shape)
        return data + noise

    def window_slicing(self,data, window_ratio=0.8):
        """
        随机截取子序列并线性插值到原始长度
        Args:
            data: [timesteps, features]
            window_ratio: 截取窗口比例 (0-1)
        Returns:
            augmented_data: 增强后的数据
        """
        data = data.reshape(-1,1)
        print(f'data shape is {data.shape}')
        orig_steps = data.shape[0]
        window_length = int(orig_steps * window_ratio)

        # 随机选择起始点
        start = np.random.randint(0, orig_steps - window_length)
        end = start + window_length

        # 截取子窗口并插值
        sliced = data[start:end]
        x_old = np.linspace(0, 1, window_length)
        x_new = np.linspace(0, 1, orig_steps)
        print(f'x_old is {x_old}')
        return np.array([np.interp(x_new, x_old, sliced[:, i]) for i in range(data.shape[1])]).T

    def time_warp(self,data, scale_range=(0.8, 1.2), shift_range=(-5, 5)):
        """
        时间轴缩放和平移
        Args:
            scale_range: 缩放因子范围 (e.g., 0.8表示压缩到80%长度)
            shift_range: 平移步数范围
        """
        data = data.reshape(-1, 1)
        print(f'data shape is {data.shape}')
        timesteps = data.shape[0]

        # 随机缩放和平移
        scale = np.random.uniform(*scale_range)
        shift = np.random.randint(*shift_range)

        # 生成新时间轴
        x_orig = np.arange(timesteps)
        x_new = np.clip((x_orig - shift) / scale, 0, timesteps - 1)

        # 线性插值
        return np.array([np.interp(x_new, x_orig, data[:, i]) for i in range(data.shape[1])]).T

    def fourier_perturb(self,data, drop_ratio=0.1):
        """
        通过傅里叶变换扰动高频成分（修正版）
        """
        # print(f'data is {data}')
        fft = np.fft.rfft(data, axis=0)
        timesteps = data.shape[0]

        # 获取频率数量并生成索引
        num_freq = fft.shape[0]
        freq_indices = np.arange(num_freq)  # [0, 1, 2, ..., num_freq-1]

        # 计算需要丢弃的频率数量（至少1个，最多保留最低频）
        num_drop = max(1, int(num_freq * drop_ratio))  # 至少丢弃1个高频
        num_drop = min(num_drop, num_freq - 1)  # 确保不超过索引范围

        # 从非直流分量（索引1开始）中随机选择丢弃的索引
        drop_indices = np.random.choice(freq_indices[1:], num_drop, replace=False)
        fft[drop_indices] = 0

        # 逆变换并返回实数部分
        augmented = np.fft.irfft(fft, n=timesteps, axis=0).real

        aug_data = []
        for i in augmented:
            if i <0:
                i = abs(i)
            aug_data.append(i)

        return aug_data


    def Sample_expansion(self, df, area_code,time_list=['2024']):
        """
        按年份整块复制扩充样本数据
        :param df: 原始数据框（必须包含'time'列）
        :param time_list: 需要扩充的年份列表（如['2023','2024']）
        :return: 扩充后的数据框
        """
        print(f'time_list is {time_list}')
        # 检查time列存在性

        if 'time' not in df.columns:
            raise ValueError("DataFrame必须包含'time'列")
        if not time_list:
            self.logger.info(f'time_list 为空，返回原df')
            return df

        # 转换时间格式并排序
        df = df.copy()
        df['time'] = pd.to_datetime(df['time'])
        df = df.sort_values('time').reset_index(drop=True)

        #训练关联模型


        self.create_rele_model(df=df,area_code=area_code)

        # 创建年度数据块
        expanded_blocks = []
        # import matplotlib.pyplot as plt
        # import matplotlib
        # a = sorted([f.name for f in matplotlib.font_manager.fontManager.ttflist])
        # plt.rcParams['font.family'] = 'SimHei'  # 替换为你选择的字体
        # 按年份分组处理

        # method_list = ["self.fourier_perturb(data=target_values)",
        #                "self.window_slicing(data=target_values)",
        #                "self.add_gaussian_noise(data=target_values)",
        #                "self.time_warp(data=target_values)"]

        method_list = ["self.fourier_perturb(data=target_values)",
                       ]

        year_data = []
        mean_df = None
        targets = ['tempAvg', 'tempHigh', 'tempLow']
        min_len = math.inf
        for year, year_df in df.groupby(df['time'].dt.year):

            self.logger.info(f'year is {year}')
            # print(f'year type is {type(year)}')

            if year in [2022,2023]:
                mean_df = year_df.copy()
                _data = mean_df['actDayCivilUsedAvg'].values
                # 假定缺的数据是前边的
                dlen = len(_data)
                print(f'dlen is {dlen}')
                print(f'min_len is {min_len}')
                if dlen < min_len:
                    min_len = dlen
                    print(f'min_len is {min_len}')
                year_data.append(_data[-min_len:])

            # 检查是否需要复制当前年份
            for copy_count in range(time_list.count(str(year))):  # 修改循环变量名
                copied_df = year_df.copy()

                for m in method_list:


                    new_df = copied_df.drop(targets,axis=1)
                    # 增强原始预测指标项
                    target_values = new_df['actDayCivilUsedAvg'].values
                    new_df['actDayCivilUsedAvg'] = eval(m)


                    # plt.plot(target_values, label='真实值')
                    # plt.plot(new_df['actDayCivilUsedAvg'].values, label='预测值')
                    # plt.legend()
                    # plt.show()


                    # 预测与之关联指标
                    temps =self.use_rele_model(df=new_df,area_code=area_code,targets=targets)
                    print(f'temps shape is {np.array(temps).shape},new_df length is {len(new_df)}')
                    new_df['tempAvg'] = temps[0]
                    new_df['tempHigh'] = temps[1]
                    new_df['tempLow'] = temps[2]


                    new_df = new_df[-len(copied_df):]  # 确保截取正确长度

                    expanded_blocks.append(new_df)

                self.logger.info(f"已生成{year}年第{copy_count + 1}次复制（{len(year_df)}条）")  # 使用正确的变量名

            # 先扩充，后添加原始年份数据
            expanded_blocks.append(year_df)

        # 再增加一个两年平均的数据
        # print(f'year_data is {year_data}')
        if len(year_data) == 0 :
            print(f'year_data length is 0')
            year_data = np.array([0] * min_len).mean(axis=0)
        elif len(year_data) == 1 :
            print('year_data length is 1')
            year_data = np.array(year_data[0]).mean(axis=0)
        else:
            print(f'year_data length is 2')
            year_data = np.array(year_data).mean(axis=0)

        #print(f'np.array(year_data) shape is {np.array(year_data).shape}')






        self.logger.info(f'year_data shape is {year_data.shape}')

        copied_df = mean_df.drop(targets, axis=1)[-min_len:]
        copied_df['actDayCivilUsedAvg'] = year_data
        # 预测与之关联指标
        temps = self.use_rele_model(df=copied_df, area_code=area_code, targets=targets)
        print(f'temps shape is {np.array(temps).shape},copied_df length is {len(copied_df)}')
        copied_df['tempAvg'] = temps[0]
        copied_df['tempHigh'] = temps[1]
        copied_df['tempLow'] = temps[2]

        # 插在正数第二位置
        expanded_blocks.insert(1,copied_df)

        # 合并所有数据块
        expanded_df = pd.concat(expanded_blocks)

        # 重置索引（不重新排序）
        expanded_df = expanded_df.reset_index(drop=True)
        self.logger.info(f"数据扩充完成，总条数：{len(expanded_df)}（原始：{len(df)}）")
        return expanded_df



    def add_heating_label(self,df):
        # 统一处理逻辑：不考虑年份，只根据月份和日期判断

        month = df.month
        day = df.day

        # 1. 完整采暖月份：12月、1月、2月
        if month in [12, 1, 2]:
            return 1

        # 2. 11月：从15日开始（含15日）
        if month == 11 and day >= 15:
            return 1

        # 3. 3月：15日及之前
        if month == 3 and day <= 15:
            return 1

        return -1


    def heating_aug(self,x):

        if float(x) > 0:

            return -1
        else:
            return 1


    def label_winter(self,df):
        month = df.month

        # 1. 完整采暖月份：12月、1月、2月
        if month in [11,12, 1, 2,3]:
            return 1
        else:
            return -1

    def tempera_feature_engine(self,data):

        data['tempAvg_lag_1'] = data['tempAvg'].shift(1)

        data['heating_label'] = data['time'].apply(lambda x:self.add_heating_label(x))

        # 删除第一个类别（减少共线性）
        dummy_df = pd.get_dummies(
            data['heating_label'],
            prefix='heating_label',
            drop_first=False
        )
        # print(dummy_df)

        data = pd.concat([data, dummy_df], axis=1)

        data['winter'] = data['time'].apply(lambda x:self.label_winter(x))

        data['hdd'] = data['tempAvg'].apply(lambda x:max((19-x),0))
        data['hdd_lag_1'] = data['hdd'].shift(1)

        # 衍生特征
        data['hdd_7d_sum'] = data['hdd'].rolling(7).sum()  # 7天累计HDD
        data['hdd_change'] = data['hdd'].diff() / data['hdd'].shift(1)  # 变化率
        data['effective_hdd'] = np.where(data['hdd'] > 5, data['hdd'] - 5, 0)  # 有效HDD

        data['heating_label_1'] = data['tempAvg'].apply(lambda x:self.heating_aug(x))
        # 示例：基于温度的动态分段特征
        data['temp_segment'] = pd.cut(data['tempAvg'],
                                      bins=[-20, 0, 5, 10, 15, 30,50],
                                      labels=['extreme_cold', 'cold', 'cool', 'mild', 'warm','holt'])

        # 计算整个连续低温段的长度（每个低温天显示所在连续段的总天数）
        # data['consecutive_cold'] = (
        #     data['tempAvg'].lt(5).astype(int)
        #     .groupby((data['tempAvg'] >= 5).cumsum())
        #     .transform('sum')
        # )

        # 计算累计连续低温天数（从连续低温开始逐日累加）
        data['consecutive_cold'] = (
            data['tempAvg'].lt(5).astype(int)
            .groupby((data['tempAvg'] >= 5).cumsum())
            .cumsum()
        )

        # 重要：滞后特征 + 窗口统计
        data['lag_1'] = data['dayCivilUsedAvg'].shift(1)
        data['rolling_mean_3d'] = data['dayCivilUsedAvg'].rolling(window=3).mean().shift(1)  # 避免未来泄露

        # sin cos

        data['tempAvg_sin'] = np.sin(2 * np.pi * data['dayCivilUsedAvg'] / 120)

        return data

    def fetch_train_data_(self, area_code,start_date=None,end_date=None,time_list = [],drop_nan = True):

        feature_service = FeatureService()
        data_service = DataService()


        ori_df = data_service.fetch_train_data_(area_code = area_code,start_date=start_date,end_date=end_date,drop_nan = drop_nan)
        self.logger.info(f'ori_df length is  {len(ori_df)}')
        # ori_df = data_service.load_data(ori_df)
        df = data_service.load_data(ori_df)


        # 温度特征工程
        df = feature_service.tempera_feature_engine(data=df)

        # 温度段encoding
        df = feature_service.process_tempera_encoding(sorted_df=df)



        # 节假日encoding
        df = feature_service.process_holiday_encoding(df)

        # 天气encoding
        df = feature_service.process_weather_encoding(df)

        # 时间特征工程
        df = feature_service.process_time_features(df,feature_service.TIME_FEATURE_LIST)

        # 温度标准差
        df = feature_service.calculate_temp_std(df)

        # 滚动特征
        df = feature_service.calculate_gas_ratio(df,gas_cols = feature_service.TARGET_FEATURE_LIST)

        # fft特征
        df = feature_service.calculate_fft_features(df, target_cols = feature_service.TARGET_FEATURE_LIST)

        # 交互特征
        df = feature_service.inter_feature(df=df)

        # 未来特征
        df = feature_service.further_encoding(df, days = self.TARGET_DAYS, cols=feature_service.FURTHER_FEATURE_LIST)

        # 数据扩充
        self.logger.info(f'time_list is {time_list}')
        self.logger.info(f'df length is {len(df)}')
        # if len(df) > 700:
        #     df = feature_service.Sample_expansion(df, area_code=area_code,time_list=time_list)
        # else:
        #     pass

        # 不要冬天 -1:常日    1:采暖日
        if self.DIST_HEATING_SEASON:
            df = df[df['heating_label'] == -1]
            # df = df[df['winter'] == -1]

        df = self.stl_dec(df=df)

        # print(f'df is {df}')

        df = df.iloc[:-self.TARGET_DAYS]

        return df

    def fetch_prediction_data_(self, area_code, days=60):

        feature_service = FeatureService()
        data_service = DataService()
        df = data_service.fetch_prediction_data_(area_code=area_code, days=days)
        # print(f'fetch_prediction_data_ df is {df}')
        df = data_service.load_data(df)

        # df = feature_service.process_holiday_encoding(df)
        # df = feature_service.process_time_features(df,feature_service.TIME_FEATURE_LIST)
        #
        # #df = feature_service.calculate_temp_std(df)
        # df = feature_service.calculate_gas_ratio(df,gas_cols = feature_service.TARGET_FEATURE_LIST)
        # df = feature_service.calculate_fft_features(df, target_cols = feature_service.TARGET_FEATURE_LIST)
        # #df.to_csv("file_path.csv",index=False, encoding='utf_8_sig',date_format='%Y-%m-%d %H:%M:%S')
        # df = feature_service.process_weather_encoding(df)

        # 温度特征工程
        df = feature_service.tempera_feature_engine(data=df)

        # 温度段encoding
        df = feature_service.process_tempera_encoding(sorted_df=df)

        # 节假日encoding
        df = feature_service.process_holiday_encoding(df)

        # 天气encoding
        df = feature_service.process_weather_encoding(df)

        # 时间特征工程
        df = feature_service.process_time_features(df, feature_service.TIME_FEATURE_LIST)

        # 温度标准差
        df = feature_service.calculate_temp_std(df)

        # 滚动特征
        df = feature_service.calculate_gas_ratio(df, gas_cols=feature_service.TARGET_FEATURE_LIST)

        # fft特征
        df = feature_service.calculate_fft_features(df, target_cols=feature_service.TARGET_FEATURE_LIST)

        # 交互特征
        df = feature_service.inter_feature(df=df)

        # 不要冬天 -1:常日    1:采暖日
        # df = df[df['heating_label'] == -1]

        # print(f'df1 is {df}')

        # 未来特征
        df = feature_service.further_encoding(df, days=feature_service.TARGET_DAYS,
                                              cols=feature_service.FURTHER_FEATURE_LIST)
        print(f'df2 is {df}')
        df = df.iloc[:-feature_service.TARGET_DAYS]

        return df.tail(days)

    def fetch_prediction_data_ys(self, area_code, start_date,end_date,hist_len,pred_len):

        feature_service = FeatureService()
        data_service = DataService()
        df = data_service.fetch_prediction_data_ys(area_code=area_code, str_start_date=start_date,str_end_date=end_date,hist_len=hist_len,pred_len=pred_len)
        # print(f'fetch_prediction_data_ df is {df}')
        df = data_service.load_data(df)

        # df = feature_service.process_holiday_encoding(df)
        # df = feature_service.process_time_features(df,feature_service.TIME_FEATURE_LIST)
        #
        # #df = feature_service.calculate_temp_std(df)
        # df = feature_service.calculate_gas_ratio(df,gas_cols = feature_service.TARGET_FEATURE_LIST)
        # df = feature_service.calculate_fft_features(df, target_cols = feature_service.TARGET_FEATURE_LIST)
        # #df.to_csv("file_path.csv",index=False, encoding='utf_8_sig',date_format='%Y-%m-%d %H:%M:%S')
        # df = feature_service.process_weather_encoding(df)

        # 温度特征工程
        df = feature_service.tempera_feature_engine(data=df)

        # 温度段encoding
        df = feature_service.process_tempera_encoding(sorted_df=df)

        # 节假日encoding
        df = feature_service.process_holiday_encoding(df)

        # 天气encoding
        df = feature_service.process_weather_encoding(df)

        # 时间特征工程
        df = feature_service.process_time_features(df, feature_service.TIME_FEATURE_LIST)

        # 温度标准差
        df = feature_service.calculate_temp_std(df)

        # 滚动特征
        df = feature_service.calculate_gas_ratio(df, gas_cols=feature_service.TARGET_FEATURE_LIST)

        # fft特征
        df = feature_service.calculate_fft_features(df, target_cols=feature_service.TARGET_FEATURE_LIST)

        # 交互特征
        df = feature_service.inter_feature(df=df)

        # 不要冬天 -1:常日    1:采暖日
        # df = df[df['heating_label'] == -1]

        # print(f'df1 is {df}')

        # 未来特征
        df = feature_service.further_encoding(df, days=feature_service.TARGET_DAYS,
                                              cols=feature_service.FURTHER_FEATURE_LIST)
        print(f'df2 is {df}')
        df = df.iloc[:-feature_service.TARGET_DAYS]

        return df.tail(hist_len)


    def fetch_lgb_prediction_data_(self, area_code, start_date = '',end_date = ''):

        feature_service = FeatureService()

        self.logger.info(f'fetch_lgb_prediction_data_ start_date is {start_date},end_date is {end_date}')

        data_service = DataService()
        df = data_service.fetch_network_data_(area_code, start_date, end_date,predict_label = True)
        print(f'fetch_lgb_prediction_data_ df is {df}')
        df = data_service.load_data(df)

        # 温度特征工程
        df = feature_service.tempera_feature_engine(data=df)

        # 温度段encoding
        df = feature_service.process_tempera_encoding(sorted_df=df)

        # 节假日encoding
        df = feature_service.process_holiday_encoding(df)

        # 天气encoding
        df = feature_service.process_weather_encoding(df)

        # 时间特征工程
        df = feature_service.process_time_features(df, feature_service.TIME_FEATURE_LIST)

        # 温度标准差
        df = feature_service.calculate_temp_std(df)

        # 滚动特征
        df = feature_service.calculate_gas_ratio(df, gas_cols=feature_service.TARGET_FEATURE_LIST)

        # fft特征
        df = feature_service.calculate_fft_features(df, target_cols=feature_service.TARGET_FEATURE_LIST)

        # 交互特征
        df = feature_service.inter_feature(df=df)

        # 不要冬天 -1:常日    1:采暖日
        # df = df[df['heating_label'] == -1]

        # print(f'df1 is {df}')

        # 未来特征
        df = feature_service.further_encoding(df, days=feature_service.TARGET_DAYS,
                                              cols=feature_service.FURTHER_FEATURE_LIST)


        return df

    def _load_feature_config(self):
        """加载特征配置文件"""
        config_path = Path(__file__).parent.parent.parent / 'configs' / 'feature.yaml'
        try:
            with open(config_path, encoding='utf-8') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            self.logger.error(f"特征配置文件未找到：{config_path}")
            return {}
        except Exception as e:
            self.logger.error(f"配置文件解析失败：{str(e)}")
            return {}




