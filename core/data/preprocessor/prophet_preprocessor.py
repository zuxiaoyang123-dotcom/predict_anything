



import pandas as pd
import numpy as np
from pathlib import Path


from core.data.feature_service import FeatureService

from utils.logger_util import LoggerUtil
logger = LoggerUtil.get_logger(__name__)



PROJECT_DIR = Path(__file__).resolve().parent.parent.parent.parent

logger.info(f'========PROJECT_DIR  is {PROJECT_DIR}=======')



from utils.config_loader import ConfigLoader


class ProphetPreprocessor():

    def __init__(self,algorithm_name='prophet',
                 ):

        # 不同算法加载不同配置
        self.algorithm_name = algorithm_name
        print(f'self.algorithm_name is {self.algorithm_name}')
        # 算法参数
        self.params = ConfigLoader().load(self.algorithm_name)


        self.test_ratio = self.params.data_params['test_ratio']
        self.val_ratio = self.params.data_params['val_ratio']
        self.hist_len = self.params.data_params['hist_len']
        self.pred_len = self.params.data_params['pred_len']

        self.feature_cols = self.params.data_params['features']
        self.target_col = self.params.data_params['target']



    def process(self,start_date ='',end_date = '',area_code = ''):


        # 获取数据
        feature_service = FeatureService()
        raw_df = feature_service.fetch_train_data_(area_code=area_code,time_list=[])
        self.data = self._preprocess_data(raw_df)
        self.data_x, self.data_y = self._create_dataset(self.data)



        # 数据集划分
        total_len = len(self.data) - self.hist_len - self.pred_len
        # print(f'total_len is {total_len}')
        test_split = int(total_len * (1 - self.test_ratio))

        self.indices = range(test_split, total_len)
        logger.info(f'self.indices is {self.indices}')

        self.data_x,self.data_y = self.data_x[self.indices],self.data_y[self.indices]
        logger.info(f'self.data_x shape is {self.data_x.shape}')
        logger.info(f'self.data_y shape is {self.data_y.shape}')

        # y去掉最后一个维度
        # self.data_x, self.data_y = self.data_x.squeeze(axis = -1),self.data_y.squeeze(axis = -1)
        # logger.info(f'self.data_x shape is {self.data_x.shape}')
        self.data_y = self.data_y.squeeze(axis = -1)
        logger.info(f'self.data_y shape is {self.data_y.shape}')


        return (self.data_x,self.data_y)


    def _create_dataset(self, data):

        # shape : [batch_size,seq_len]

        X = []
        Y = []
        # print(f'data is {data}')
        for sidx in range(len(data) - self.hist_len - self.pred_len):


            y_input = data.iloc[sidx:sidx + self.hist_len][self.feature_cols]
            y_output = data.iloc[sidx + self.hist_len:sidx + self.hist_len + self.pred_len][self.target_col]
            X.append(y_input)
            Y.append(y_output)



        return np.array(X), np.array(Y)

    def _preprocess_data(self, df):

        df[self.target_col] = df[self.target_col].astype(float)

        return df


if __name__ == '__main__':
    pp = ProphetPreprocessor()
    test_x , test_y = pp.process(area_code='320116')
    print(f'test_x is {test_x.shape}')
    print(f'test_y is {test_y.shape}')