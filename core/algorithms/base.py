from abc import ABC, abstractmethod
from datetime import datetime
from typing import List, Dict,Union


class BaseAlgorithm(ABC):

    @abstractmethod
    def load_config(self, algorithm_name:str):
        """加载配置文件"""


    @abstractmethod
    def train(self,area_code:str,hist_start_date: Union[str,datetime], hist_end_date: Union[str,datetime]):
        """使用指定时间范围的数据训练模型"""

    @abstractmethod
    def evaluate(self,draw_pic:bool=False,area_code:str='001'):
        """模型评估"""

    @abstractmethod
    def predict(self, area_code:str,start_date: Union[str,datetime], end_date: Union[str,datetime]) -> List[Dict]:
        """生成指定日期范围的预测结果"""



    @abstractmethod
    def save_model(self, model_path: str,model: object):
        """保存模型到指定路径"""


    @classmethod
    @abstractmethod
    def load_model(cls, model_path: str) -> "BaseAlgorithm":
        """从磁盘加载模型"""