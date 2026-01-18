from typing import  Dict,List
from datetime import datetime, timedelta

class ResultPostprocessor:
    @staticmethod
    def generate_date_labels(start_date: datetime, days: int) -> List[str]:
        """生成日期标签列表"""
        return [
            (start_date + timedelta(days=i)).strftime("%Y-%m-%d")
            for i in range(days)
        ]

    @staticmethod
    def align_results(predictions: Dict[str, List], date_labels: List[str]) -> Dict:
        """按日期对齐多个算法的预测结果"""
        aligned = {date: {} for date in date_labels}
        for algo_name, values in predictions.items():
            for idx, date in enumerate(date_labels):
                aligned[date][algo_name] = values[idx]
        return aligned