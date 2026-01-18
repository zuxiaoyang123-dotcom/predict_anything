import datetime
from datetime import datetime,timedelta,date
import pandas as pd
import numpy as np
import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.logger_util import LoggerUtil  

logger = LoggerUtil.get_logger(__name__)
import yaml  # 新增yaml库导入
#指的是从平台获取哪些数据


GET_DATA_URL = os.getenv('GET_DATA_URL',default='http://192.168.30.77:8082/api/v1/gasPredict/trainData/')

class DataService:
    """Core data loading and preprocessing service"""
    
    def __init__(self):
          # 新增配置加载逻辑

        
        self.config = self._load_feature_config()
        self.TARGET_FEATURE_LIST = self.config.get('target_feature_list', [])
        self.TARGET_DAYS = self.config.get('TARGET_DAYS', 30)
        self.SOURSE_DAYS = self.config.get('SOURSE_DAYS', 60)
        self.TODAY = self.config.get('today', "20250401")  # 新增配置项
 # 修正变量名拼写错误
        self.LOAD_COLUMNS = self.config.get('load_columns', []) + self.TARGET_FEATURE_LIST


        # 删除旧的GasPredictionLogger导入和初始化代码
        # from utils.logger import GasPredictionLogger
    def exclude_data(self, df, exclude_cols = ['time']):
        """
        从给定的 DataFrame 中删除指定的列。

        Args:
            df (pandas.DataFrame): 要处理的 DataFrame。
            exclude_cols (list, optional): 要删除的列名列表，默认为 ['time']。

        Returns:
            pandas.DataFrame: 删除指定列后的 DataFrame。
        """
        try:
            # 检查要删除的列是否存在于 DataFrame 中
            valid_cols = [col for col in exclude_cols if col in df.columns]
            if valid_cols:
                df = df.drop(columns=valid_cols)
                logger.info(f"成功删除列: {valid_cols}")
            else:
                logger.info("没有要删除的有效列。")
            return df
        except Exception as e:
            logger.error(f"删除列时出错: {str(e)}")
            raise

    def load_data(self, df,load_columns = None,date_fmt = "%Y-%m-%d %H:%M:%S"):
        # 如果存在data列则重命名为time
        if load_columns is None:
            load_columns = self.LOAD_COLUMNS    
        if 'date' in df.columns:
            df = df.rename(columns={'date': 'time'})
        if not all(col in df.columns for col in load_columns):
            missing_columns = [col for col in load_columns if col not in df.columns]
            logger.error(f"Missing required columns: {missing_columns}")
            raise ValueError(f"Missing required columns: {missing_columns}")
        df_ret = df.loc[:, load_columns]

        # 解析时间并验证维度
        df_ret['time'] = self._parse_time(df_ret['time'], date_fmt)
        
        # 转换非数值列为数值类型
        for col in load_columns[1:]:
            print(f'col is {col}')
            if not np.issubdtype(df_ret[col].dtypes, np.number):
                try:
                    # 尝试转换为数值类型
                    df_ret[col] = pd.to_numeric(df_ret[col], errors='raise')
                except ValueError:
                    # 如果转换失败，使用类别编码
                    #df_ret[col] = df_ret[col].astype('category').cat.codes
                    logger.info(f"非数值列: {col}")
            if df_ret[col].values.ndim != 1:
                logger.error(f"{col}列数据维度异常: {df_ret[col].values.shape}")
                df_ret[col] = np.ravel(df_ret[col].values)
        
        df_ret = df_ret.sort_values('time').drop_duplicates('time')
        return df_ret

    def validate_data(self, df):
        """
        Validate loaded data meets minimum requirements
        
        Args:
            df: DataFrame to validate
            
        Returns:
            bool: True if data is valid
            
        Raises:
            ValueError: If data fails validation
        """
        if df.empty:
            raise ValueError("Dataframe is empty")
            
        if 'time' not in df.columns or 'gas' not in df.columns:
            raise ValueError("Missing required time or gas columns")
            
        if df['time'].isna().any():
            raise ValueError("Time column contains invalid values")
            
        return True
    def _parse_time(self, time_series, date_fmt=None):
        format_priority = [
            '%Y%m%d',
            '%Y/%m/%d %H:%M',
            '%Y-%m-%d %H:%M:%S',
            '%Y-%m-%d',
            date_fmt
        ]
        for fmt in filter(None, format_priority):
            try:
                if fmt:
                    time_data = pd.to_datetime(time_series, format=fmt, errors='coerce')
                else:
                    time_data = pd.to_datetime(time_series, errors='coerce')

                if time_data.isna().any():
                    invalid_count = time_data.isna().sum()
                    logger.warning(f"发现{invalid_count}条无效时间数据，尝试格式: {fmt}")
                    continue
                return time_data
            except Exception as e:
                logger.warning(f"日期格式 {fmt} 解析失败: {str(e)}")
                continue

        invalid_count = time_series.isna().sum()
        logger.error(f"无法解析时间数据，共{invalid_count}条无效记录")
        raise ValueError(f"无法解析时间数据，支持格式: {', '.join(filter(None, format_priority))}")

    def fetch_network_data_(self, area_code, start_date, end_date,predict_label = False,drop_nan = False):
        try:


            import requests
            request_data = {
                "areaCode": area_code,
                "startTime": start_date,
                "endTime": end_date
            }
            logger.info(f"request_data: {request_data}")


            file_name = f'{area_code}_ori_platform_data.xlsx'
            try:
                response = requests.post(
                    url=GET_DATA_URL,
                    json=request_data,
                    timeout=1200
                )
                response.raise_for_status()

                data = response.json()

                logger.info(f"code: {data.get('code')}")
                logger.info(f"message: {data.get('message')}")
                logger.info(f"uuid: {data.get('uuid')}")
                if int(data.get('code')) != 0:
                    raise ValueError(f"API返回错误: {data.get('code')}{data.get('message')}")

                # 直接返回DataFrame
                struc_data = data['data']['datas']['strucData']
                # 推理的时候也用，不能太小
                if not struc_data or len(struc_data) < 20:
                    logger.info(f"response_data: {data}")
                    logger.warning(f"API返回数据不足，区域代码: {area_code}, 开始日期: {start_date}, 结束日期: {end_date}")
                    return None
                df = pd.DataFrame(struc_data)

                if not predict_label:

                    df.to_excel(excel_writer=f'./{file_name}', index=False)


            except:
                print(f'get ori data failed')

                df = pd.read_excel(io=f'E:\pythonProject\gasvolume_predic\data\plat_form\{file_name}')

            print(f'ori df columns is : {df.columns}')
            print(f'ori df  is : {df.tail(100)}')
            #df['date'] = pd.to_datetime(df['date'])
            # 实际用气人数
            # df['usedActualNum'] = df['usedActualNum'].replace(0, df['usedActualNum'].mean())
            df['actDayCivilUsedAvg'] = df['civiGasCump'] / df['usedActualNum']
            df['actDayCivilUsedAvg'] = df['actDayCivilUsedAvg'].apply(lambda x: round(float(x), 3)).astype(float)


            # 去除异常值
            # 通过分位数确定阈值（如99%分位数）
            upper_bound = df['actDayCivilUsedAvg'].quantile(0.99)
            print(f'upper_bound is {upper_bound}')
            # 计算非异常值的均值
            normal_mean = df.loc[df['actDayCivilUsedAvg'] < upper_bound, 'actDayCivilUsedAvg'].mean()

            # 替换异常值
            df['actDayCivilUsedAvg'] = np.where(df['actDayCivilUsedAvg'] > upper_bound, normal_mean, df['actDayCivilUsedAvg'])
            df = df[df['date'] != '20250428']

            print(f'drop_nan is {drop_nan}')
            if (not predict_label) and drop_nan:
                print(f'start drop nan')
                logger.info(f'ori df length is {len(df)}')
                df = df.dropna(axis=0)
                logger.info(f'drop nan df length is {len(df)}')

            if len(df) == 0:
                raise ValueError(f"API返回错误:数据都为空值")


            else:

                return df
            
        except Exception as e:
            logger.error(f"API 返回数据：{str(e)}")

    # def fetch_train_data_(self, area_code,start_date,end_date):
    #     from datetime import datetime, timedelta
    #     if self.TODAY == "19700101":
    #         today = datetime.now()
    #     else:
    #         today = datetime.strptime(self.TODAY, "%Y%m%d")
    #     end_date = (today - timedelta(days=1) + timedelta(days=self.TARGET_DAYS)).strftime("%Y%m%d")
    #     start_date = "20210101"
    #     return self.fetch_network_data_(area_code, start_date, end_date)


    def fetch_train_data_(self, area_code,start_date=None, end_date=None,drop_nan = True):
        from datetime import datetime, timedelta

        if not start_date:
            start_date = "20210101"

        if not end_date:
            if self.TODAY == "19700101":
                today = datetime.now()
            else:
                today = datetime.strptime(self.TODAY, "%Y%m%d")
            end_date = (today - timedelta(days=1) + timedelta(days=self.TARGET_DAYS)).strftime("%Y%m%d")

        return self.fetch_network_data_(area_code, start_date, end_date,drop_nan = drop_nan)

    def fetch_evaluation_data(self, area_code):
        from datetime import datetime, timedelta
        if self.TODAY == "19700101":
            today = datetime.now()
        else:
            today = datetime.strptime(self.TODAY, "%Y%m%d")
        
        end_date = (today - timedelta(days=1) + timedelta(days=self.TARGET_DAYS)).strftime("%Y%m%d")
        start_date = today.strftime("%Y%m%d")
        return self.fetch_network_data_(area_code, start_date, end_date)    
    # def fetch_prediction_data_(self, area_code, days):
    #     from datetime import datetime, timedelta
    #     if days is None:
    #         days = self.SOURSE_DAYS
    #     if self.TODAY == "19700101":
    #         today = datetime.now()
    #     else:
    #         today = datetime.strptime(self.TODAY, "%Y%m%d")
    #     end_date = (today - timedelta(days=1) + timedelta(days=self.TARGET_DAYS)).strftime("%Y%m%d")
    #     start_date = (today - timedelta(days=days+30)).strftime("%Y%m%d")
    #     logger.info(f'predict start_date is {start_date},end_date is {end_date}')
    #     return self.fetch_network_data_(area_code, start_date, end_date,predict_label = True)


    def fetch_prediction_data_(self, area_code, days):

        if days is None:
            days = self.SOURSE_DAYS
        if self.TODAY == "19700101":
            today = datetime.now()
        else:
            today = datetime.strptime(self.TODAY, "%Y%m%d")
        logger.info(f'predict today is {today}')
        end_date = (today - timedelta(days=1) + timedelta(days=self.TARGET_DAYS)).strftime("%Y%m%d")
        start_date = (today - timedelta(days=days+30)).strftime("%Y%m%d")
        logger.info(f'predict start_date is {start_date},end_date is {end_date}')
        return self.fetch_network_data_(area_code, start_date, end_date,predict_label = True)

    def fetch_prediction_data_ys(self, area_code, str_start_date,str_end_date,hist_len,pred_len):
        print(f'type str_end_date is {type(str_end_date)}')
        _start_date = datetime.strptime(str_start_date,'%Y%m%d').date()
        start_date = (_start_date - timedelta(days=hist_len + pred_len)).strftime("%Y%m%d")
        end_date = (_start_date + timedelta(days=pred_len-1)).strftime("%Y%m%d")
        logger.info(f'predict start_date is {start_date},end_date is {end_date}')
        return self.fetch_network_data_(area_code, start_date, end_date,predict_label = True)



    def save_to_csv(self,df):
        try:
            file_path, _ = QFileDialog.getSaveFileName(
                self, "保存文件", "", "CSV Files (*.csv)")
            
            if file_path:
                # 处理中文路径和编码问题
                if not file_path.lower().endswith('.csv'):
                    file_path += '.csv'
                
                df.to_csv(file_path, 
                                    index=False, 
                                    encoding='utf_8_sig',
                                    date_format='%Y-%m-%d %H:%M:%S')
                logger.info(f"文件已保存至：{file_path}")
                #QtWidgets.QMessageBox.information(self, "保存成功", f"文件已保存至：{file_path}")
        except Exception as e:
            logger.error(f"CSV保存失败：{str(e)}", exc_info=True)
    def _load_feature_config(self):
        """加载特征配置文件"""
        config_path = Path(__file__).parent.parent.parent / 'configs' / 'feature.yaml'
        try:
            with open(config_path, encoding='utf-8') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            logger.error(f"特征配置文件未找到：{config_path}")
            return {}
        except Exception as e:
            logger.error(f"配置文件解析失败：{str(e)}")
            return {}

