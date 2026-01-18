
from fbprophet import Prophet
import pandas as pd
import json



from utils.logger_util import LoggerUtil
logger = LoggerUtil.get_logger(__name__)


class ProphetModel():

    """Prophet结构定义"""
    def __init__(self,
                 data,
                 output_size = 30,
                 freq = 'D',
                 changepoint_prior_scale = 0.005,
                 changepoint_range = 0.9,
                 seasonality_mode = 'multiplicative',
                 yearly_seasonality = True,
                 weekly_seasonality = False,
                 daily_seasonality=True,
                 seasonality_prior_scale=8.0):
        logger.info(f'data is {data}')
        self.df = pd.DataFrame(data=data)
        self.df.sort_values(by='ds',inplace=True)
        logger.info(f'sorted df is :\n{self.df}')
        self.output_size = output_size
        self.freq = freq
        self.changepoint_prior_scale = changepoint_prior_scale
        self.changepoint_range = changepoint_range
        self.seasonality_mode = seasonality_mode
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.daily_seasonality = daily_seasonality
        self.seasonality_prior_scale = seasonality_prior_scale



    def forward(self):

        model = Prophet(
            growth='linear',  # 线性增长模型
            changepoint_prior_scale=self.changepoint_prior_scale,  # 中等趋势灵活性
            changepoint_range=self.changepoint_range,  # 允许后90%时间段出现趋势变化
            seasonality_mode='multiplicative',  # 加法模式 (additive)：周期性波动的振幅不随趋势变化 乘法模式 (multiplicative)：周期性振幅随趋势增长而放大
            yearly_seasonality=self.yearly_seasonality,  # 自动拟合年周期
            weekly_seasonality=self.weekly_seasonality,  # 自动拟合周周期
            daily_seasonality=True,  # 不拟合日周期
            seasonality_prior_scale=self.seasonality_prior_scale,  # 增强周期性效应

        )

        model.fit(self.df)

        logger.info(f'self.output_size is {self.output_size}')
        logger.info(f'self.freq is {self.freq}')
        future = model.make_future_dataframe(periods=self.output_size, include_history=False, freq=self.freq)
        forecast = model.predict(future)
        forecast['ds'] = forecast['ds'].astype(str)
        result = json.loads(forecast.to_json(orient='records'))
        return result


