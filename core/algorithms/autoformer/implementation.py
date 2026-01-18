import time
import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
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


# 2. Autoformer 模型组件 - 简化版自相关机制
class AutoCorrelation(nn.Module):
    def __init__(self, d_model, n_heads, factor=1, attention_dropout=0.1):
        super(AutoCorrelation, self).__init__()
        self.factor = factor
        self.dropout = nn.Dropout(attention_dropout)
        self.n_heads = n_heads
        self.d_model = d_model
        self.d_head = d_model // n_heads

        # 投影层
        self.query_projection = nn.Linear(d_model, d_model)
        self.key_projection = nn.Linear(d_model, d_model)
        self.value_projection = nn.Linear(d_model, d_model)
        self.out_projection = nn.Linear(d_model, d_model)

    def time_delay_agg(self, queries, keys, values):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape

        # 确保序列长度一致
        if S != L:
            keys = keys[:, :L, :, :]
            values = values[:, :L, :, :]

        # 简化的自相关计算
        # 使用点积注意力替代复杂的FFT计算
        scores = torch.einsum("blhe,bshe->bhls", queries, keys) / math.sqrt(E)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        # 聚合值
        out = torch.einsum("bhls,bshd->blhd", attn, values)
        out = out.reshape(B, L, H * E)
        return out

    def forward(self, queries, keys, values):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads
        E = self.d_head

        # 投影到多头空间
        queries = self.query_projection(queries).view(B, L, H, E)
        keys = self.key_projection(keys).view(B, S, H, E)
        values = self.value_projection(values).view(B, S, H, E)

        # 时延聚合
        out = self.time_delay_agg(queries, keys, values)
        out = self.out_projection(out)
        return out


class AutoformerEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff=None, dropout=0.1):
        super(AutoformerEncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = AutoCorrelation(
            d_model=d_model,
            n_heads=n_heads,
            attention_dropout=dropout
        )
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x):
        # Auto-Correlation
        attn_out = self.attention(x, x, x)
        x = self.norm1(x + self.dropout(attn_out))

        # Feed Forward
        y = x
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y)


class AutoformerDecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff=None, dropout=0.1):
        super(AutoformerDecoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attention = AutoCorrelation(
            d_model=d_model,
            n_heads=n_heads,
            attention_dropout=dropout
        )
        self.cross_attention = AutoCorrelation(
            d_model=d_model,
            n_heads=n_heads,
            attention_dropout=dropout
        )
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x, cross):
        # Self-Attention
        attn_out = self.self_attention(x, x, x)
        x = self.norm1(x + self.dropout(attn_out))

        # Cross-Attention
        attn_out = self.cross_attention(x, cross, cross)
        x = self.norm2(x + self.dropout(attn_out))

        # Feed Forward
        y = x
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm3(x + y)


class SeriesDecomposition(nn.Module):
    def __init__(self, kernel_size):
        super(SeriesDecomposition, self).__init__()
        self.kernel_size = kernel_size
        self.avg_pool = nn.AvgPool1d(kernel_size, stride=1, padding=kernel_size // 2, count_include_pad=False)

    def forward(self, x):
        # 输入形状: [batch, seq_len, channels]
        if x.dim() == 2:
            x = x.unsqueeze(-1)

        # 转置为 [batch, channels, seq_len]
        x = x.transpose(1, 2)

        # 计算趋势成分
        trend = self.avg_pool(x)

        # 计算季节性成分
        seasonal = x - trend

        # 转置回原始形状
        seasonal = seasonal.transpose(1, 2)
        trend = trend.transpose(1, 2)

        return seasonal, trend


# 3. Autoformer 主模型
class AutoformerModel(nn.Module):


    def __init__(self, enc_in, dec_in,seq_len, pred_len, d_model=128, n_heads=4,
                 e_layers=2, d_layers=1, d_ff=512, moving_avg=25, dropout=0.1):
        super(AutoformerModel, self).__init__()

        self.enc_in = enc_in
        self.dec_in = dec_in
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.e_layers = e_layers
        self.d_layers = d_layers
        self.d_ff = d_ff
        self.moving_avg = moving_avg
        self.dropout = dropout

        # 编码器
        self.enc_embedding = nn.Linear(self.enc_in, self.d_model)
        self.dec_embedding = nn.Linear(self.dec_in, self.d_model)

        # 分解模块
        self.decomp = SeriesDecomposition(self.moving_avg)

        # 编码器
        self.encoder = nn.ModuleList([
            AutoformerEncoderLayer(self.d_model, self.n_heads, self.d_ff, self.dropout)
            for _ in range(self.e_layers)
        ])

        # 解码器
        self.decoder = nn.ModuleList([
            AutoformerDecoderLayer(self.d_model, self.n_heads, self.d_ff, self.dropout)
            for _ in range(self.d_layers)
        ])

        # 输出层,只输出一个维度（用气量本身）
        self.projection = nn.Linear(self.d_model, 1)

    def forward(self, enc_x, dec_x):
        # === 编码器部分 ===
        # 1. 编码器输入嵌入
        global seasonal_part
        enc_out = self.enc_embedding(enc_x)  # [B, L, D]

        # 2. 分解编码器输入
        enc_seasonal, enc_trend = self.decomp(enc_out.permute(0, 2, 1))
        enc_seasonal = enc_seasonal.permute(0, 2, 1)
        enc_trend = enc_trend.permute(0, 2, 1)

        # 3. 编码器处理（只处理季节性部分）
        for layer in self.encoder:
            enc_seasonal = layer(enc_seasonal)

        # === 解码器部分 ===
        # 1. 解码器输入嵌入
        dec_out = self.dec_embedding(dec_x)  # [B, 2*pred_len, D]

        # 2. 初始化解码器趋势部分
        # 使用编码器趋势的最后部分作为初始趋势
        trend_init = enc_trend[:, -self.pred_len:, :].repeat(1, 2, 1)  # [B, 2*pred_len, D]

        # 3. 渐进式分解（逐层处理）
        trend_accum = torch.zeros_like(trend_init)  # 累积趋势

        for layer in self.decoder:
            # 分解当前输入
            seasonal_part, trend_part = self.decomp(dec_out.permute(0, 2, 1))
            seasonal_part = seasonal_part.permute(0, 2, 1)
            trend_part = trend_part.permute(0, 2, 1)

            # 累积趋势
            trend_accum = trend_accum + trend_part

            # 使用解码器层处理季节性部分
            seasonal_part = layer(seasonal_part, enc_seasonal)

            # 准备下一层输入：季节性部分 + 初始趋势
            dec_out = seasonal_part + trend_init

        # === 最终预测 ===
        # 1. 组合最终结果：季节性输出 + 累积趋势
        final_out = seasonal_part + trend_accum

        # 2. 只取未来部分（后pred_len个时间步）
        future_out = final_out[:, -self.pred_len:, :]

        # 3. 投影到输出空间
        pred = self.projection(future_out)

        return pred[:, :, 0]  # 只返回目标特征预测



class AutoformerAlgorithm(BaseAlgorithm):


    def __init__(self,task_id = None):


        super().__init__()

        logger.info(f'==={self.__class__.__name__}===')
        self.algorithm_name = 'autoformer'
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

        self.enc_in = self.params.model_params['input_size']
        self.dec_in = self.params.model_params['input_size']
        self.output_size = self.params.model_params['output_size']
        self.seq_len = self.params.model_params['seq_len']

        self.d_model = self.params.model_params['d_model']
        self.n_heads = self.params.model_params['n_heads']
        self.e_layers = self.params.model_params['e_layers']
        self.d_layers = self.params.model_params['d_layers']
        self.d_ff = self.params.model_params['d_ff']
        self.moving_avg = self.params.model_params['moving_avg']
        self.dropout = self.params.model_params['dropout']

        self.batch_size = self.params.training_params['batch_size']
        self.epochs = self.params.training_params['epochs']
        self.learning_rate = self.params.training_params['learning_rate']
        self.patience_counter = self.params.training_params['patience_counter']

        self.hist_len = self.params.data_params['hist_len']
        self.pred_len = self.params.data_params['pred_len']
        self.features = self.params.data_params['features']

    def load_config(self, config_path:str):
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
            "enc_in": self.enc_in,
            "dec_in": self.dec_in,
            "seq_len": self.seq_len,
            "pred_len": self.output_size,  # 必须是list
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "e_layers": self.e_layers,
            "d_layers": self.d_layers,
            "d_ff": self.d_ff,
            "moving_avg": self.moving_avg,
            "dropout": self.dropout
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
                model = AutoformerModel(
                    **params
                ).to(self.device)

                # 训练配置

                # criterion = nn.MSELoss()
                criterion = nn.HuberLoss(reduction='mean', delta=1.0)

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
                    for batch_enc, batch_dec, batch_y in train_loader:


                        enc_x = batch_enc.to(self.device)
                        dec_x = batch_dec.to(self.device)
                        y = batch_y.to(self.device).squeeze(dim=-1)
                        optimizer.zero_grad()
                        outputs = model(enc_x, dec_x)
                        loss = criterion(outputs, y)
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
                        # print(f'batch_enc shape is {batch_enc.shape}')
                        train_loss += loss.item() * batch_enc.size(0)
                    train_loss /= len(train_loader.dataset)
                    train_loss_list.append(train_loss)



                    # ----------------- 验证阶段 -----------------
                    model.eval()
                    val_loss = 0.0
                    with torch.no_grad():
                        for batch_enc, batch_dec, batch_y in val_loader:
                            # print(f'batch_enc shape is {batch_enc.shape}')

                            enc_x = batch_enc.to(self.device)
                            dec_x = batch_dec.to(self.device)
                            batch_y = batch_y.to(self.device).squeeze(dim=-1)

                            outputs = model(enc_x, dec_x)
                            loss = criterion(outputs, batch_y)
                            val_loss += loss.item() * batch_enc.size(0)

                    val_loss /= len(val_loader.dataset)
                    val_loss_list.append(val_loss)
                    # ----------------- 学习率调整与模型保存 -----------------
                    # scheduler.step(val_loss)  # 根据验证损失调整学习率

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        logger.info(f'best_val_loss is {best_val_loss}')
                        # 保存最好模型对象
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

    def evaluate(self, draw_pic=False, area_code='320000'):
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
        os.path.exists(model_dir) or os.mkdir(model_dir)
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
                    for batch_enc, batch_dec, batch_y in test_loader:

                        enc_x = batch_enc.to(self.device)
                        dec_x = batch_dec.to(self.device)
                        batch_y = batch_y.to(self.device).squeeze(dim=-1)
                        outputs = model(enc_x, dec_x)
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


    # TODO 修改获取实时数据方式

    def predict(self, area_code, start_date, end_date) -> List[Dict]:

        # area_code 赋值给 self.task_id
        if not self.task_id:
            logger.info(f'self.task_id 未传入!把area_code 赋值给 self.task_id')
            self.task_id = area_code

        logger.info(f'enter method predict')

        """生成预测结果"""

        # 最优模型路径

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

        df = clean_dataset(df=df,feature=self.features)
        # print(f'ori current df is {df}')
        # 标准化
        current_data = scaler_features.transform(df)
        # print(f'scaler current df is {current_data}')

        # print(f'ori current df is {df.columns}')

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
            {"date": date, "preValue": round(float(value), 7), "upValue": round(float(value) * 1.1, 7),
             "downValue": round(float(value) * 0.9, 7)}
            for date, value in zip(date_labels, y_preds)
        ]




    def save_model(self, model_path: str,model:AutoformerModel):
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
                "enc_in": model.enc_in,
                "dec_in": model.dec_in,
                "seq_len": model.seq_len,
                "pred_len": model.pred_len,
                "d_model": model.d_model,
                "n_heads": model.n_heads,
                "e_layers": model.e_layers,
                "d_layers": model.d_layers,
                "d_ff": model.d_ff,
                "moving_avg": model.moving_avg,
                "dropout": model.dropout
            }
        }, model_path)
        logger.info(f'save model path {model_path}')
    @classmethod
    def load_model(cls, model_path: str) -> "AutoformerAlgorithm":
        logger.info(f'start load model')
        """加载预训练模型"""
        instance = cls()
        checkpoint = torch.load(model_path)


        # 重建模型结构,必须加载__init__中每一个参数
        instance.model = AutoformerModel(
            enc_in=checkpoint["config"]["enc_in"],
            dec_in=checkpoint["config"]["dec_in"],
            seq_len=checkpoint["config"]["seq_len"],
            pred_len=checkpoint["config"]["pred_len"],
            d_model=checkpoint["config"]["d_model"],
            n_heads=checkpoint["config"]["n_heads"],
            e_layers=checkpoint["config"]["e_layers"],
            d_layers=checkpoint["config"]["d_layers"],
            d_ff=checkpoint["config"]["d_ff"],
            moving_avg=checkpoint["config"]["moving_avg"],
            dropout=checkpoint["config"]["dropout"],
        ).to(instance.device)

        # 加载参数
        instance.model.load_state_dict(checkpoint["model_state"])
        instance.scaler_features = checkpoint["scaler_features"]
        instance.scaler_target = checkpoint["scaler_target"]
        logger.info(f'load model over')
        return instance

