
import numpy as np
import pandas as pd
from datetime import datetime,timedelta
from typing import List, Dict,Union
import requests

from core.algorithms.base import BaseAlgorithm
from core.data.preprocessor.factory import PreprocessorFactory
from core.data.feature_service import FeatureService

from core.evaluation.base import TimeSeriesEvaluator


from utils.config_loader import ConfigLoader
from utils.algorithm_utils import draw_part_pic,draw_conts_pic,check_time,clean_dataset
from utils.logger_util import LoggerUtil
logger = LoggerUtil.get_logger(__name__)

from pathlib import Path
import os

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent.parent

logger.info(f'========PROJECT_DIR  is {PROJECT_DIR}=======')

class ProphetAlgorithm(BaseAlgorithm):
    """符合BaseAlgorithm接口的LSTM实现"""

    def __init__(self,task_id = None):
        super().__init__()
        self.algorithm_name = 'prophet'
        self.task_id = task_id

        logger.info(f'self.task_id is {self.task_id}')
        self.model = None

        # 在训练流程的self.preprocessor.process赋值

        self.test_dataset = None

        self.preprocessor = PreprocessorFactory.get_preprocessor(self.algorithm_name,task_id=self.task_id)

        # 算法参数
        if task_id:
            config_path = f'{task_id}_{self.algorithm_name}'
        else:
            config_path = self.algorithm_name
        logger.info(f'{self.__class__.__name__} start load config')
        logger.info(f'{self.__class__.__name__} config_path is {config_path}')
        self.params = self.load_config(config_path=config_path)
        logger.info(f'{self.__class__.__name__} load config over')

        self.output_size = self.params.model_params['output_size']


        self.changepoint_prior_scale = self.params.model_params['changepoint_prior_scale']
        self.changepoint_range = self.params.model_params['changepoint_range']
        self.seasonality_mode = self.params.model_params['seasonality_mode']
        self.yearly_seasonality = self.params.model_params['yearly_seasonality']
        self.weekly_seasonality = self.params.model_params['weekly_seasonality']
        self.daily_seasonality = self.params.model_params['daily_seasonality']
        self.seasonality_prior_scale = self.params.model_params['seasonality_prior_scale']

        self.url = self.params.training_params['url']


        self.pred_len = self.params.data_params['pred_len']
        self.hist_len = self.params.data_params['hist_len']
        self.data_num = self.params.data_params['data_num']
        self.features = self.params.data_params['features']
        self.target = self.params.data_params['target']

    def load_config(self, config_path: str):
        """加载配置文件"""

        return ConfigLoader().load(algorithm_name=config_path)

    def train(self,area_code:str,hist_start_date: Union[datetime,str], hist_end_date: Union[datetime,str]):

        # 数据加载与预处理
        self.test_dataset = self.preprocessor.process(
            area_code=area_code,
            start_date=hist_start_date,
            end_date=hist_end_date
        )

        # area_code 赋值给 self.task_id
        if not self.task_id:
            logger.info(f'self.task_id 未传入!把area_code 赋值给 self.task_id')
            self.task_id = area_code


    def evaluate(self, draw_pic=False, area_code='001'):
        """使用训练好的模型和切分好的数据集评估"""

        y_preds_list = []
        y_true_list = []


        # 生成日期标签
        his_date_labels = [
            (datetime.now() - timedelta(days=i)).strftime("%Y%m%d")
            for i in range(self.hist_len)
        ]

        # 日期排序，从小到大
        his_date_labels = his_date_labels[::-1]
        logger.info(f'his_date_labels is {his_date_labels}')

        for batch_X, batch_y in zip(self.test_dataset[0][:self.data_num],self.test_dataset[1][:self.data_num]):

            data_list = []
            for x,date in zip(batch_X,his_date_labels):
                # logger.info(f'x  is {x}')
                # logger.info(f'x shape is {x.shape}')
                features_dict = dict(zip(self.features[1:], x[1:]))

                # logger.info(f'features_dict is {features_dict}')
                features_dict.update({'y':x[0],'ds':date})
                # logger.info(f'update features_dict is {features_dict}')
                data_list.append(features_dict)
            # print(data_list)

            data = {'data': data_list,
                    'output_size': self.pred_len,
                    'seasonality_mode':self.seasonality_mode,
                    'changepoint_prior_scale':self.changepoint_prior_scale,
                    'weekly_seasonality':self.weekly_seasonality,
                    'daily_seasonality':self.daily_seasonality,
                    'seasonality_prior_scale':self.seasonality_prior_scale
                    }

            result_data = requests.request(method='POST',url=self.url,json=data).json()
            res_list = result_data['result']
            y_preds = [res['yhat'] for res in res_list]
            logger.info(f'y_preds is {y_preds}')
            y_preds_list.append(y_preds)
            logger.info(f'batch_y shape is {batch_y.shape}')
            y_true_list.append(batch_y)


        metrics = TimeSeriesEvaluator().evaluate(true_values=y_true_list, pred_values=y_preds_list)
        logger.info(f'==========metrics========== \n{metrics}')
        metrics_list = []
        metrics_dict = {}
        params = {
                'output_size': self.pred_len,
                'seasonality_mode': self.seasonality_mode,
                'changepoint_prior_scale': self.changepoint_prior_scale,
                'changepoint_range': self.changepoint_range,
                'yearly_seasonality': self.yearly_seasonality,
                'weekly_seasonality': self.weekly_seasonality,
                'daily_seasonality': self.daily_seasonality,
                'seasonality_prior_scale': self.seasonality_prior_scale
                }


        algo_info = {}
        all_params = {}
        all_params['data_params'] = self.params.data_params
        all_params['training_params'] = self.params.training_params
        # _params = {k: [v] for k, v in params.items()}
        all_params['model_params'] = params

        algo_info['algorithm_name'] = self.algorithm_name
        algo_info['algorithm_info'] = all_params

        metrics_dict['name'] = 'prophet_0'
        metrics_dict['params'] = algo_info
        metrics_dict['metric'] = metrics
        metrics_dict['train_time'] = ''
        metrics_list.append(metrics_dict)

        # 画图
        logger.info(f'=======draw picture is {draw_pic}=======')
        if draw_pic:

            for i in range(3):
                draw_part_pic(
                    project_dir=PROJECT_DIR,
                    algorithm_name=self.algorithm_name,
                    y_preds_list=y_preds_list,
                    y_true_list=y_true_list,
                    area_code=f'{self.task_id}_{i}')

            draw_conts_pic(
                project_dir=PROJECT_DIR,
                algorithm_name=self.algorithm_name,
                y_preds_list=y_preds_list,
                y_true_list=y_true_list,
                area_code=self.task_id)
        return metrics_list

    def predict(self, area_code,start_date, end_date) -> List[Dict]:

        # area_code 赋值给 self.task_id
        if not self.task_id:
            logger.info(f'self.task_id 未传入!把area_code 赋值给 self.task_id')
            self.task_id = area_code




        # 实时数据
        feature_service = FeatureService()
        df = feature_service.fetch_prediction_data_(area_code=area_code, days=self.hist_len)
        df = df[-self.hist_len:]
        df = clean_dataset(df=df, feature=self.features)
        logger.info(f'df is \n{df}')
        current_data = df[self.features].values




        # current_data = [i[0] for i in current_datas]
        logger.info(f'current_data shape is {current_data.shape}')
        # current_data = current_datas[:self.hist_len]

        # 时间过滤
        start_date, end_date = check_time(start_date=start_date, end_date=end_date, check=False)

        # 生成日期标签

        # 生成历史数据日期标签
        his_date_labels = [
            (start_date - timedelta(days=i))
            for i in range(self.hist_len)
        ]

        # 日期排序，从小到大
        his_date_labels = his_date_labels[::-1]
        # logger.info(f'his_date_labels is {his_date_labels}')

        data_list = []
        for x, date in zip(current_data, his_date_labels):
            # 日期转字符串

            features_dict = dict(zip(self.features[1:], x[1:]))

            # logger.info(f'features_dict is {features_dict}')
            features_dict.update({'y': x[0], 'ds': date.strftime("%Y%m%d")})
            data_list.append(features_dict)

        logger.info(f'self.pred_len is {self.pred_len}')

        # 请求参数
        data = {'data': data_list,
                'output_size': self.pred_len,
                'seasonality_mode': self.seasonality_mode,
                'changepoint_prior_scale': self.changepoint_prior_scale,
                'weekly_seasonality': self.weekly_seasonality,
                'daily_seasonality': self.daily_seasonality,
                'seasonality_prior_scale': self.seasonality_prior_scale
                }

        result_data = requests.request(method='POST', url=self.url, json=data).json()
        res_list = result_data['result']
        y_preds = [res['yhat'] for res in res_list]
        # logger.info(f'y_preds is {y_preds}')

        # 生成日期标签
        date_labels = [
            (start_date + timedelta(days=i))
            for i in range(self.pred_len)
        ]

        # 时间过滤
        df = pd.DataFrame({'date':date_labels,'value':y_preds})
        # print(f'ori df is {df}')
        # df['date'] = df['date'].apply(lambda x:datetime.strptime(x,'%Y%m%d'))
        df = df[(df['date'] >= start_date) & (df['date'] <= end_date) ]
        # print(f'filter df is {df}')
        df['date'] = df['date'].apply(lambda x: datetime.strftime(x, '%Y%m%d'))

        date_labels = df['date'].values
        y_preds = df['value'].values

        return [
            {"date": date, "preValue": round(float(value),4),"upValue":round(float(value) * 1.1,4),"downValue":round(float(value) * 0.9,4)}
            for date, value in zip(date_labels, y_preds)
        ]

    @classmethod
    def save_model(self, model_path: str,model:object):
        pass

    @classmethod
    def load_model(cls, model_path: str) :
        pass


if __name__ == '__main__':
    algor = ProphetAlgorithm()
    algor.train(area_code='320000',hist_start_date='',hist_end_date='')
    evaluate = algor.evaluate(area_code='320000',draw_pic=True)
    print(f'evaluate is {evaluate}')
    r = algor.predict(start_date='20250513',end_date='20250612',area_code='320000')
    print(f'r is {r}')
    _pred = []
    for data in r:
        value = data['preValue']
        _pred.append(value)
    _true = [0.64,0.62,0.65,0.64,0.7,0.72,0.69,0.69,0.68,0.7,0.59,0.56,0.55,0.56,0.58,0.63,0.7,0.6,0.59,0.57,0.53,0.48,0.48,0.5,0.44,0.43,0.42,0.38,0.41,0.45]

    from sklearn.metrics import mean_absolute_percentage_error

    mape = mean_absolute_percentage_error(y_true=_true,y_pred=_pred)
    print(f'mape is {mape}')