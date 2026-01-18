import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.nn.utils import weight_norm
import numpy as np
import pandas as pd
from datetime import datetime,timedelta
from typing import List, Dict,Union
from itertools import product
import traceback


from core.algorithms.base import BaseAlgorithm
from core.data.preprocessor.factory import PreprocessorFactory
from core.data.feature_service import FeatureService
from core.evaluation.base import TimeSeriesEvaluator


from utils.config_loader import ConfigLoader
from utils.algorithm_utils import draw_part_pic,draw_conts_pic,draw_loss,check_time,clean_dataset
from utils.logger_util import LoggerUtil
logger = LoggerUtil.get_logger(__name__)


from pathlib import Path
import os

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent.parent

logger.info(f'========PROJECT_DIR  is {PROJECT_DIR}=======')


# 这个函数是用来修剪卷积之后的数据的尺寸，让其与输入数据尺寸相同。
class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


# 这个就是TCN的基本模块，包含8个部分，两个（卷积+修剪+relu+dropout）
# 里面提到的downsample就是下采样，其实就是实现残差链接的部分。不理解的可以无视这个
class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        self.conv1 = weight_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = weight_norm(nn.Conv1d(n_outputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TemporalConvNet(nn.Module):
    def __init__(self, num_inputs, num_channels, kernel_size=2, dropout=0.2):
        super(TemporalConvNet, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i - 1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size - 1) * dilation_size, dropout=dropout)]

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        # 输入形状: (seq_len, batch_size, input_size)
        x = x.permute(1, 2, 0)  # 转换为 (batch_size, input_size, seq_len)
        # print(f'tcn input x permute shape {x.shape}')
        x = self.network(x)
        # print(f'tcn network x permute shape {x.shape}')
        return x.permute(2, 0, 1)


class TCN_GRUModel(nn.Module):


    """GRU神经网络结构定义"""

    def __init__(self, input_size,num_channels,hidden_size,dropout,output_size):
        super().__init__()

        self.input_size = input_size
        self.num_channels = num_channels
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.dropout = dropout

        self.tcn = TemporalConvNet(num_inputs=self.input_size, num_channels=[self.input_size] * self.num_channels, kernel_size=3, dropout=self.dropout)
        self.gru = nn.GRU(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            batch_first=False
        )
        self.linear = nn.Linear(self.hidden_size, self.output_size)

    def forward(self, x):
        # print(f'ori x shape {x.shape}')
        # TCN 处理
        tcn_out = self.tcn(x)  # (batch, seq_len, tcn_output)
        # print(tcn_out.shape)
        # GRU 处理最后一个时间步
        out, hn = self.gru(tcn_out)

        x = hn.squeeze(dim=0)
        x = self.linear(x)
        return x

class TCN_GRUAlgorithm(BaseAlgorithm):
    """符合BaseAlgorithm接口的GRU实现"""

    def __init__(self,task_id = None):
        super().__init__()
        logger.info(f'==={self.__class__.__name__}===')
        self.algorithm_name = 'tcn_gru'
        self.task_id = task_id
        logger.info(f'self.task_id is {self.task_id}')
        # 训练流程赋值
        self.model_dict = {}
        self.all_params = []
        self.cost_time_dict = {}
        # 加载模型赋值
        self.model = None

        # 在训练流程的self.preprocessor.process赋值
        self.scaler_features = None
        self.scaler_target = None

        self.test_dataset = None
        self.preprocessor = PreprocessorFactory.get_preprocessor(self.algorithm_name,task_id=self.task_id)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 算法参数
        if task_id:
            config_path = f'{task_id}_{self.algorithm_name}'
        else:
            config_path = self.algorithm_name
        logger.info(f'{self.__class__.__name__} start load config')
        logger.info(f'{self.__class__.__name__} config_path is {config_path}')
        self.params = self.load_config(config_path=config_path)
        logger.info(f'{self.__class__.__name__} load config over')


        self.input_size = self.params.model_params['input_size']
        self.hidden_size = self.params.model_params['hidden_size']
        self.num_channels = self.params.model_params['num_channels']
        self.dropout = self.params.model_params['dropout']
        self.output_size = self.params.model_params['output_size']

        self.batch_size = self.params.training_params['batch_size']
        self.epochs = self.params.training_params['epochs']
        self.learning_rate = self.params.training_params['learning_rate']
        self.patience_counter = self.params.training_params['patience_counter']

        self.hist_len = self.params.data_params['hist_len']
        self.pred_len = self.params.data_params['pred_len']
        self.features = self.params.data_params['features']

        logger.info(f'===GRUAlgorithm===')

    def load_config(self, config_path: str):
        """加载配置文件"""

        return ConfigLoader().load(algorithm_name=config_path)

    def train(self, area_code: str, hist_start_date: Union[datetime, str], hist_end_date: Union[datetime, str]):

        logger.info(f'===train===')

        """模型训练流程"""

        # 数据加载与预处理
        train_dataset, val_dataset, self.test_dataset, self.scaler_features, self.scaler_target = self.preprocessor.process(
            area_code=area_code,
            start_date=hist_start_date,
            end_date=hist_end_date
        )

        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=True)

        logger.info(f'====self.model====')

        # 参数网格
        param_grid = {
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "num_channels": self.num_channels,
            "dropout": self.dropout,
            "output_size": self.output_size,

        }
        # 生成所有参数组合
        self.all_params = [dict(zip(param_grid.keys(), v)) for v in product(*param_grid.values())]

        logger.info(f'self.all_params is {len(self.all_params)}')

        # area_code 赋值给 self.task_id
        if not self.task_id:
            logger.info(f'self.task_id 未传入!把area_code 赋值给 self.task_id')
            self.task_id = area_code

        for idx, params in enumerate(self.all_params):

            logger.info(f'params is {params}')

            # 模型路径
            model_name = f'{self.task_id}_{self.algorithm_name}_{idx}'

            # model_path = os.path.join(PROJECT_DIR, f'models/{model_name}.pth')
            model_dir = os.path.join(PROJECT_DIR, f'models/{area_code}')
            os.path.exists(model_dir) or os.mkdir(model_dir)
            model_path = os.path.join(model_dir, f'{model_name}.pth')

            logger.info(f'model_path is {model_path}')

            time_info_dict = {}
            t1 = time.time()
            time_info_dict['start_time'] = time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(time.time()))


            try:

                # 模型初始化
                model = TCN_GRUModel(
                    **params
                ).to(self.device)

                # 训练配置
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=float(self.learning_rate))
                # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min')

                # 训练与验证循环
                best_val_loss = float('inf')
                patience_counter = 0
                train_loss_list = []
                val_loss_list = []
                for epoch in range(self.epochs):
                    # ----------------- 训练阶段 -----------------
                    model.train()
                    train_loss = 0.0
                    for batch_X, batch_y in train_loader:
                        batch_X, batch_y = batch_X.permute(dims=(1, 0, 2)).to(self.device), batch_y.to(self.device)

                        optimizer.zero_grad()

                        outputs = model(batch_X)
                        batch_y = batch_y.squeeze(dim=-1)
                        loss = criterion(outputs, batch_y)
                        loss.backward()

                        #梯度检查
                        for param in model.parameters():
                            if param.grad is not None:
                                if torch.isnan(param.grad).any():
                                    logger.warn("NaN detected in gradients!")
                                    break
                                if torch.isinf(param.grad).any():
                                    logger.warn("Inf detected in gradients!")
                                    break
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 梯度裁剪

                        optimizer.step()
                        # print(f'batch_X shape is {batch_X.shape}')
                        train_loss += loss.item() * batch_X.size(1)
                    train_loss /= len(train_loader.dataset)
                    train_loss_list.append(train_loss)



                    # ----------------- 验证阶段 -----------------
                    model.eval()
                    val_loss = 0.0
                    with torch.no_grad():
                        for batch_X, batch_y in val_loader:
                            batch_X, batch_y = batch_X.permute(dims=(1, 0, 2)).to(self.device), batch_y.to(self.device)
                            outputs = model(batch_X)
                            batch_y = batch_y.squeeze(dim=-1)
                            loss = criterion(outputs, batch_y)
                            val_loss += loss.item() * batch_X.size(1)
                    val_loss /= len(val_loader.dataset)
                    val_loss_list.append(val_loss)
                    # ----------------- 学习率调整与模型保存 -----------------
                    # scheduler.step(val_loss)  # 根据验证损失调整学习率

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        logger.info(f'best_val_loss is {best_val_loss}')
                        # 保存模型对象，最好状况保存模型对象
                        self.model_dict[model_name] = model
                        self.save_model(model_path=model_path, model=model)
                        patience_counter = 0  # 早停计数器重置
                    else:
                        patience_counter += 1
                        if patience_counter >= self.patience_counter:  # 早停条件
                            logger.warn("早停触发")
                            break

                    # ----------------- 打印日志 -----------------
                    if epoch % 1 == 0:
                        logger.info(f"Epoch {epoch + 1:03d} | "
                                    f"Train Loss: {train_loss:.4f} | "
                                    f"Val Loss: {val_loss:.4f} | "
                                    f"LR: {optimizer.param_groups[0]['lr']:.2e}")

                # loss损失画图
                save_file_name = f'{model_name}'
                draw_loss(algorithm_name=save_file_name, train_loss_list=train_loss_list,
                          val_loss_list=val_loss_list)

                t2 = time.time()
                cost_time = t2 - t1

                time_info_dict['end_time'] = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time()))
                time_info_dict['cost_time'] = round(cost_time,4)
                self.cost_time_dict[model_name] = time_info_dict
                logger.info(f'train cost avg time is : {cost_time}s')


            except Exception as e:
                logger.error(f'{model_name} 训练错误：{traceback.format_exc()}')

    def evaluate(self, draw_pic=False, area_code='001'):
        """使用训练好的模型和切分好的数据集评估"""

        # 因为需要画连续图，所以不能shuffle
        test_loader = DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False)

        logger.info(f'test_loader length is {len(test_loader)}')

        metrics_list = []
        best_mape = float('inf')
        best_y_preds_list = []
        best_y_true_list = []

        # 把效果最好的模型保存到此路径，推理时调用
        # infer_model_path = os.path.join(PROJECT_DIR, f'models/{self.task_id}_{self.algorithm_name}.pth')
        model_dir = os.path.join(PROJECT_DIR, f'models/{area_code}')
        infer_model_path = os.path.join(model_dir, f'{self.task_id}_{self.algorithm_name}.pth')

        t1 = time.time()
        for model_name in self.model_dict:

            try:
                metrics_dict = {}


                # 加载模型
                # model_path = os.path.join(PROJECT_DIR, f'models/{model_name}.pth')
                model_dir = os.path.join(PROJECT_DIR, f'models/{area_code}')
                model_path = os.path.join(model_dir, f'{model_name}.pth')

                logger.info(f'model_path is {model_path}')
                algor_inst = self.load_model(model_path=model_path)
                model = algor_inst.model
                model = model.to(self.device)
                idx = int(model_name.split('_')[-1])
                params = self.all_params[idx]

                y_preds_list = []
                y_true_list = []

                with torch.no_grad():
                    for batch_X, batch_y in test_loader:
                        batch_X, batch_y = batch_X.permute(dims=(1, 0, 2)).to(self.device), batch_y.to(self.device)

                        outputs = model(batch_X)
                        outputs = outputs.cpu()
                        logger.info(f'outputs shape is {outputs.shape}')
                        # tensor转np
                        batch_y = batch_y.squeeze(dim=-1).cpu().numpy()
                        logger.info(f'batch_y shape is {batch_y.shape}')
                        y_preds_list.extend(outputs)
                        y_true_list.extend(batch_y)

                # logger.info(f'y_true_list shape is {np.array(y_true_list).shape}')
                # logger.info(f'y_preds_list shape is {np.array(y_preds_list).shape}')

                # logger.info(f'inverse before y_preds_list is {y_preds_list}')
                # 反归一化

                y_preds_list, y_true_list = self.inverse_data(y_preds=y_preds_list, y_trues=y_true_list)

                # logger.info(f'inverse after y_preds_list is {y_preds_list}')
                # logger.info(f'inverse after y_true_list shape is {np.array(y_true_list).shape}')
                # logger.info(f'inverse after y_preds_list shape is {np.array(y_preds_list).shape}')

                # 评估
                metrics = TimeSeriesEvaluator().evaluate(true_values=y_true_list, pred_values=y_preds_list)
                logger.info(f'==========params is======== {params}')
                logger.info(f'==========metrics========== {metrics}')
                mape = metrics['MAPE']
                if mape < best_mape:
                    best_mape = mape
                    self.save_model(model_path=infer_model_path, model=model)
                    best_y_preds_list = y_preds_list
                    best_y_true_list = y_true_list
                    logger.info(f'==========best mape is {best_mape}==========')

                # 保存评估结果
                # 这么存是为了方便测试使用，存的和和训练请求的算法参数一样
                algo_info = {}
                all_params = {}
                all_params['data_params'] = self.params.data_params
                all_params['training_params'] = self.params.training_params
                _params = {k: [v] for k, v in params.items()}
                all_params['model_params'] = _params

                algo_info['algorithm_name'] = self.algorithm_name
                algo_info['algorithm_info'] = all_params

                metrics_dict['params'] = algo_info
                metrics_dict['name'] = model_name
                metrics_dict['metric'] = metrics
                metrics_dict['train_time'] = self.cost_time_dict[model_name]
                metrics_list.append(metrics_dict)

                logger.info(f'algorithm {model_name} :\nmetrics_list is {metrics_list}')

                t2 = time.time()
                logger.info(f'evaluate cost avg time is : {(t2 - t1) / len(self.all_params)}s')

                # 删除原模型
                os.remove(path=model_path)
                logger.info(f'remove model: {model_path}')

            except Exception as e:
                logger.error(f'{model_name} evaluate error is : {e}')

        # 循环外，得到最好模型的预测值与真实值，画图。画图函数内部不再需要反归一化了
        logger.info(f'=======draw picture is {draw_pic}=======')
        if draw_pic:

            for i in range(3):
                draw_part_pic(
                    project_dir=PROJECT_DIR,
                    algorithm_name=self.algorithm_name,
                    y_preds_list=best_y_preds_list,
                    y_true_list=best_y_true_list,
                    area_code=f'{self.task_id}_{i}')

            draw_conts_pic(
                project_dir=PROJECT_DIR,
                algorithm_name=self.algorithm_name,
                y_preds_list=best_y_preds_list,
                y_true_list=best_y_true_list,
                area_code=self.task_id)

        return metrics_list

    def inverse_data(self, y_preds, y_trues):
        y_pred_list = []
        y_true_list = []
        for y_pred, y_true in zip(y_preds, y_trues):
            # 反归一化
            y_pred = self.scaler_target.inverse_transform(X=np.array(y_pred).reshape(-1, 1))
            y_true = self.scaler_target.inverse_transform(X=np.array(y_true).reshape(-1, 1))

            y_pred_list.append(y_pred.squeeze(axis=-1))
            y_true_list.append(y_true.squeeze(axis=-1))

        return y_pred_list, y_true_list

    def predict(self, area_code, start_date, end_date) -> List[Dict]:

        # area_code 赋值给 self.task_id
        if not self.task_id:
            logger.info(f'self.task_id 未传入!把area_code 赋值给 self.task_id')
            self.task_id = area_code




        model_name = f'{self.task_id}_{self.algorithm_name}'
        # model_path = os.path.join(PROJECT_DIR, f'models/{model_name}.pth')
        model_dir = os.path.join(PROJECT_DIR, f'models/{area_code}')
        model_path = os.path.join(model_dir, f'{model_name}.pth')

        logger.info(f'model_path is {model_path}')

        algor_inst = self.load_model(model_path=model_path)
        model = algor_inst.model
        model = model.to(self.device)
        scaler_features = algor_inst.scaler_features
        scaler_target = algor_inst.scaler_target

        t1 = time.time()
        # 实时数据
        feature_service = FeatureService()
        df = feature_service.fetch_prediction_data_ys(area_code=area_code, start_date=start_date, end_date=end_date,
                                                      hist_len=self.hist_len, pred_len=self.pred_len)
        df = df[-self.hist_len:]
        logger.info(f'{self.__class__.__name__} ori current df is \n{df}')
        # 保证和训练数据字段顺序一致
        df = df[self.features]
        df = clean_dataset(df=df, feature=self.features)


        # print(f'ori current df is {df}')
        # 标准化
        current_data = scaler_features.transform(df)
        # print(f'scaler current df is {current_data}')

        # (60, 1, n)
        current_data = np.expand_dims(a=current_data, axis=1)
        # current_data = np.random.randint(3,5,(60,1,10))
        print(f'current_data shape is {current_data.shape}')

        input_tensor = torch.tensor(data=current_data, dtype=torch.float32).to(self.device)

        # 执行预测
        model.eval()
        with torch.no_grad():
            preds = model(input_tensor).cpu().numpy()[0]

        # 预测结果反标准化
        preds = scaler_target.inverse_transform(preds.reshape(-1, 1)).flatten()

        t2 = time.time()
        # logger.info(f'inference cost avg time is : {(t2 - t1) / len(self.all_params)}s')

        start_date, end_date = check_time(start_date=start_date, end_date=end_date, check=False)

        # 生成日期标签
        date_labels = [
            (start_date + timedelta(days=i))
            for i in range(self.pred_len)
        ]


        logger.info(f'date_labels is {date_labels}')

        # 时间过滤
        df = pd.DataFrame({'date': date_labels, 'value': preds})
        logger.info(f'ori df is \n{df}')
        # df['date'] = df['date'].apply(lambda x:datetime.strptime(x,'%Y%m%d'))
        df = df[(df['date'] >= start_date) & (df['date'] <= end_date)]
        logger.info(f'filter df is \n{df}')
        df['date'] = df['date'].apply(lambda x: datetime.strftime(x, '%Y%m%d'))

        date_labels = df['date'].values
        y_preds = df['value'].values

        return [
            {"date": date, "preValue": round(float(value), 4), "upValue": round(float(value) * 1.1, 4),
             "downValue": round(float(value) * 0.9, 4)}
            for date, value in zip(date_labels, y_preds)
        ]




    def save_model(self, model_path: str,model:TCN_GRUModel):
        """保存模型和预处理参数"""

        #config 中必须加入__init__中每一个参数
        if os.path.exists(model_path):
            os.remove(model_path)
            logger.info(f'remove model path {model_path}')


        torch.save({
            "model_state": model.state_dict(),
            "scaler_features": self.scaler_features,
            "scaler_target": self.scaler_target,
            "config": {
                "input_size": model.input_size,
                "num_channels": model.num_channels,
                "hidden_size": model.hidden_size,
                "dropout": model.dropout,
                "output_size": model.output_size

            }
        }, model_path)
        logger.info(f'save model path {model_path}')


    @classmethod
    def load_model(cls, model_path: str) -> "TCN_GRUAlgorithm":
        """加载预训练模型"""
        logger.info(f'start load model')
        instance = cls()
        checkpoint = torch.load(model_path)
        # print(type(checkpoint["config"]["input_size"]))
        # print(checkpoint["config"]["hidden_size"])
        # print(type(checkpoint["config"]["num_layers"]))
        # print(checkpoint["config"]["bidirectional"])
        # print(type(checkpoint["config"]["output_size"]))

        # 重建模型结构,必须加载__init__中每一个参数



        instance.model = TCN_GRUModel(
            input_size=checkpoint["config"]["input_size"],
            num_channels=checkpoint["config"]["num_channels"],
            hidden_size=checkpoint["config"]["hidden_size"],
            dropout=checkpoint["config"]["dropout"],
            output_size=checkpoint["config"]["output_size"]  # 根据实际预测长度调整
        ).to(instance.device)

        # 加载参数
        instance.model.load_state_dict(checkpoint["model_state"])
        instance.scaler_features = checkpoint["scaler_features"]
        instance.scaler_target = checkpoint["scaler_target"]
        logger.info(f'load model over')
        return instance

