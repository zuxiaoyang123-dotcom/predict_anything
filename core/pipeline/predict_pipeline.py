import traceback
from typing import Dict
import json
from datetime import datetime,timedelta
import torch
import gc
import asyncio
from core.algorithms.base import BaseAlgorithm
from core.algorithms.rnn.implementation import RNNAlgorithm
from core.algorithms.gru.implementation import GRUAlgorithm
from core.algorithms.lstm.implementation import LSTMAlgorithm
from core.algorithms.informer.implementation import InformerAlgorithm
from core.algorithms.tcn_gru.implementation import TCN_GRUAlgorithm
from core.algorithms.seq2seq.implementation import Seq2SeqAlgorithm
from core.algorithms.propt.implementation import ProphetAlgorithm
from core.algorithms.autoformer.implementation import AutoformerAlgorithm
from core.algorithms.eseq2seq.implementation import ESeq2SeqAlgorithm
from core.algorithms.gru_lgb.implementation import GruLgbAlgorithm
from core.algorithms.ori_informer.implementation import OriInformerAlgorithm


from utils.sqlite_util import _insert_or_update
from utils.algorithm_utils import save_evaluate_result,send_result
from utils.config_loader import ConfigLoader


from utils.logger_util import LoggerUtil
logger = LoggerUtil.get_logger(__name__)


class PredictPipeline:

    def __init__(self, algorithms,area_code,task_id,ori_area_code=None):

        self.task_id = task_id
        self.area_code = area_code
        self.ori_area_code = ori_area_code
        self.algorithms = self._load_models(algorithms)


        # 获取预测未来天数
        algorithm_name = algorithms[0]

        # 算法参数
        if task_id:
            config_path = f'{task_id}_{algorithm_name}'
        else:
            config_path = algorithm_name
        logger.info(f'{self.__class__.__name__} start load config')
        logger.info(f'{self.__class__.__name__} config_path is {config_path}')
        self.params = self.load_config(config_path=config_path)
        logger.info(f'{self.__class__.__name__} load config over')
        self.output_size = self.params.model_params['output_size']

    def load_config(self, config_path: str):
        """加载配置文件"""

        return ConfigLoader().load(algorithm_name=config_path)

    async def execute_async(self):
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self.execute)  # 线程池包装


    async def train_async(self,start_time,end_time):
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self.train,start_time,end_time)  # 线程池包装


    def _load_models(self, algorithm_names) -> Dict[str, BaseAlgorithm]:
        return {
            name: self._load_single_model(model_name=name)
            for name in algorithm_names
        }

    def _load_single_model(self,model_name):
        logger.info(f'model_name is {model_name}')
        logger.info(f'重新实例化对象')
        logger.info(f'_load_single_model self.task_id is {self.task_id}')

        _model = {"rnn":"RNNAlgorithm(task_id=self.task_id)",
                  "gru":"GRUAlgorithm(task_id=self.task_id)",
                  "lstm":"LSTMAlgorithm(task_id=self.task_id)",
                  "prophet":"ProphetAlgorithm(task_id=self.task_id)",
                  "informer":"InformerAlgorithm(task_id=self.task_id)",
                  "tcn_gru":"TCN_GRUAlgorithm(task_id=self.task_id)",
                  "seq2seq":"Seq2SeqAlgorithm(task_id=self.task_id)",
                  "eseq2seq": "ESeq2SeqAlgorithm(task_id=self.task_id)",
                  "autoformer": "AutoformerAlgorithm(task_id=self.task_id)",
                  "gru_lgb": "GruLgbAlgorithm(task_id=self.task_id)",
                  "ori_informer": "OriInformerAlgorithm(task_id=self.task_id)"
                  }
        algo_inst = eval(_model[model_name])
        logger.info(f'实例化对象成功')

        return algo_inst

    # 训练与评估
    def train(self,start_time,end_time):
        metrics_list = []
        try:

            idx = 0

            for algo_name, algo in self.algorithms.items():
                algo_info = {}
                # print(f'self.area_code is {self.area_code}')
                # 1. 启用benchmark加速
                # torch.backends.cudnn.benchmark = True
                algo.train(area_code=self.area_code, hist_start_date=start_time, hist_end_date=end_time)
                metrics = algo.evaluate(draw_pic=True, area_code=self.area_code)

                algo_info['algoName'] = algo_name
                algo_info['algoMetrics'] = metrics

                metrics_list.extend(metrics)

                idx += 1


                # 分别保存结果
                save_file_name = f"{self.area_code}_{algo_name}"
                save_evaluate_result(algorithm_name=save_file_name, metrics_list=metrics_list)
                # 释放显存
                torch.cuda.empty_cache()
                gc.collect()

            logger.info(f'final metrics_list is {metrics_list}')

            # 把评估结果传给平台
            send_result(task_id=self.task_id, metrics=metrics_list[0])


        except Exception as e:
            logger.error(f'error is {e}')
            send_result(task_id=self.task_id,_flag=False)

        if not self.task_id:
            self.task_id = self.area_code

        save_evaluate_result(algorithm_name=f'{self.task_id}', metrics_list=metrics_list)




    def predict(self,start_time,end_time):
        from utils.algorithm_utils import get_meter


        idx = 0
        if not start_time:
            start_time = datetime.now().strftime('%Y%m%d')
        if not end_time:
            end_time = (datetime.now().date() + timedelta(days=int(self.output_size))).strftime('%Y%m%d')


        result = []
        for algo_name, algo in self.algorithms.items():


            pred_result = algo.predict(area_code=self.area_code,start_date=start_time,end_date=end_time)


            idx += 1


            # 释放显存
            torch.cuda.empty_cache()
            gc.collect()

            new_pred_result = []
            for res in pred_result:
                res.pop('downValue')
                res.pop('upValue')

                new_pred_result.append(res)

            result.extend(new_pred_result)

        # 表数量
        num_meter = get_meter(area_code=self.ori_area_code)

        logger.info(f'num_meter is {num_meter}')

        for r in result:
            aug_pre_value = round(r['preValue'] * num_meter * 10000,3)
            r['preValue'] = aug_pre_value

        return result


    def execute(self):

        pred_results = []
        idx = 0
        metrics_list = []
        for algo_name, algo in self.algorithms.items():
            try:
                algo_info = {}
                print(f'self.area_code is {self.area_code}')
                algo.train(area_code=self.area_code,hist_start_date='',hist_end_date='')
                metrics = algo.evaluate(draw_pic=True,area_code=self.area_code)
                start_date = datetime.now().strftime('%Y%m%d')
                end_date = (datetime.now().date() + timedelta(days=30)).strftime('%Y%m%d')
                try:
                    pred_result = algo.predict(area_code=self.area_code,start_date=start_date,end_date=end_date)
                except Exception as e:
                    logger.error(f'predict error is {e}')
                    pred_result = []

                algo_info['algoName'] = algo_name
                algo_info['algoData'] = json.dumps(pred_result)
                algo_info['algoMetrics'] = json.dumps(metrics)
                pred_results.append(json.dumps(algo_info))

                metrics_list.extend(metrics)

                # algo_info['algoName'] = algo_name
                # algo_info['algoData'] = pred_result
                # algo_info['algoMetrics'] = metrics
                # pred_results.append(algo_info)

                idx += 1
                logger.info(f'pred_results is {pred_results}')
                # _insert_or_update(tb_name=self.tb_name,
                #                   task_id=self.area_code,
                #                   train_statu='1',
                #                   train_processing=f'{str(idx / len(self.algorithms.items()) * 100)}',
                #                   predict_result=json.dumps(pred_results))

                # 分别保存结果
                save_file_name = f"{self.area_code}_{algo_name}"
                save_evaluate_result(algorithm_name=save_file_name, metrics_list=metrics_list)
                # 释放显存
                torch.cuda.empty_cache()
                gc.collect()

            except Exception as e:
                logger.info(f'algorithm {algo} error:{traceback.format_exc()}')

        logger.info(f'final metrics_list is {metrics_list}')

        # 最终保存结果
        save_evaluate_result(algorithm_name=f'{self.area_code}', metrics_list=metrics_list)

        return pred_results



