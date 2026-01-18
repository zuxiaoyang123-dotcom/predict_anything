from abc import ABC, abstractmethod
from typing import Dict, Union,List
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_percentage_error,mean_absolute_error,root_mean_squared_error

class BaseEvaluator(ABC):
    """评估器抽象基类"""

    def __init__(self, metrics: Dict[str, callable]):
        self.metrics = metrics

    @abstractmethod
    def evaluate(self, true_values: Union[np.array,List], pred_values: Union[np.array,List]) -> Dict[str, float]:
        """执行评估并返回指标字典"""

    # @abstractmethod
    # def cross_validate(self, data: pd.DataFrame, n_splits=5) -> Dict[str, float]:
    #     """交叉验证评估"""


class TimeSeriesEvaluator(BaseEvaluator):
    """时间序列专用评估器"""

    def __init__(self):
        super().__init__({
            'MAE': self.calc_mae,
            'RMSE': self.calc_rmse,
            'MAPE': self.calc_mape,
            'R2': self.calc_r2
        })

    @staticmethod
    def calc_mae(y_true, y_pred):
        mae = mean_absolute_error(y_true=y_true,y_pred=y_pred)
        return round(mae,4)

    @staticmethod
    def calc_rmse(y_true, y_pred):
        rmse = root_mean_squared_error(y_true=y_true,y_pred=y_pred)
        return round(rmse,4)

    @staticmethod
    def calc_mape(y_true, y_pred):
        mape = mean_absolute_percentage_error(y_true=y_true, y_pred=y_pred)
        return round(mape,4)

    @staticmethod
    def calc_r2(y_true, y_pred):

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        return round(r2,4)

    def evaluate(self, true_values, pred_values):
        return {name: metric(true_values, pred_values)
                for name, metric in self.metrics.items()}

    # def cross_validate(self, data, n_splits=5):
    #     # 实现时间序列交叉验证
    #     from sklearn.model_selection import TimeSeriesSplit
    #     tscv = TimeSeriesSplit(n_splits)
    #
    #     metrics = {name: [] for name in self.metrics}
    #     for train_idx, test_idx in tscv.split(data):
    #         # 划分训练测试集
    #         train_data = data.iloc[train_idx]
    #         test_data = data.iloc[test_idx]
    #
    #         # 此处需调用具体算法的训练和预测方法
    #         # 伪代码示例：
    #         # model = Algorithm().train(train_data)
    #         # preds = model.predict(test_data)
    #         # fold_metrics = self.evaluate(test_data.y, preds)
    #
    #         for name, val in fold_metrics.items():
    #             metrics[name].append(val)
    #
    #     return {f"{k}_mean": np.mean(v) for k, v in metrics.items()}



if __name__ == '__main__':
    tse = TimeSeriesEvaluator()
    y_pred = np.random.randint(0,10,(100,30))
    y_true = np.random.randint(0, 10, (100, 30))
    metrics = tse.evaluate(true_values=y_true,pred_values=y_pred)
    print(metrics)