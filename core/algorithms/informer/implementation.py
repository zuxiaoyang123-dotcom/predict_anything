import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import math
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


# 1. 模型组件 -------------------------------------------------
class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super().__init__()
        self.token_conv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=1,
            padding_mode='circular')

    def forward(self, x):  # x: [batch_size, seq_len, n_features]
        x = x.permute(0, 2, 1)  # [batch, features, seq_len]
        x = self.token_conv(x)  # [batch, d_model, seq_len]
        return x.permute(0, 2, 1)  # [batch, seq_len, d_model]


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class ProbSparseAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)

        # 调整维度顺序 [batch, seq_len, n_heads, d_k] -> [batch, n_heads, seq_len, d_k]
        q = self.q_linear(q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        k = self.k_linear(k).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        v = self.v_linear(v).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)  # [B, H, L_k, D_k]

        # 计算注意力分数 [B, H, L_q, L_k]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 应用mask（可选）
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        # 稀疏化处理：选择Top-u键
        u = scores.size(-1) // 2  # 取键长度的50%
        top_scores, top_indices = torch.topk(scores, u, dim=-1)  # [B, H, L_q, u]

        # 对齐维度：扩展v以匹配查询序列长度
        v_expanded = v.unsqueeze(2).expand(-1, -1, q.size(2), -1, -1)  # [B, H, L_q, L_k, D_k]

        # 收集对应位置的v值
        index = top_indices.unsqueeze(-1).expand(-1, -1, -1, -1, self.d_k)  # [B, H, L_q, u, D_k]
        v_selected = v_expanded.gather(3, index)  # [B, H, L_q, u, D_k]

        # 计算注意力权重
        attn_weights = torch.softmax(top_scores, dim=-1)  # [B, H, L_q, u]
        output = torch.matmul(attn_weights.unsqueeze(3), v_selected).squeeze(3)  # [B, H, L_q, D_k]

        # 合并多头输出
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.out(output)


# 2. 编码器层 -----------------------------------------------
class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.attention = ProbSparseAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )
        self.downsample = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)  # 注意力蒸馏

    def forward(self, x):
        # 自注意力
        attn_out = self.attention(x, x, x)
        x = self.norm1(x + attn_out)

        # 前馈网络
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)

        # 下采样
        return self.downsample(x.transpose(1, 2)).transpose(1, 2)


# 3. 解码器层 -----------------------------------------------
class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.self_attention = ProbSparseAttention(d_model, n_heads, dropout)
        self.cross_attention = ProbSparseAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x, enc_out, tgt_mask=None):
        # 自注意力
        attn_out = self.self_attention(x, x, x, tgt_mask)
        x = self.norm1(x + attn_out)

        # 交叉注意力
        attn_out = self.cross_attention(x, enc_out, enc_out)
        x = self.norm2(x + attn_out)

        # 前馈网络
        ff_out = self.ff(x)
        x = self.norm3(x + ff_out)
        return x


# 4. Informer模型 ------------------------------------------
class MultiInputInformer(nn.Module):
    def __init__(self, enc_in, dec_in, pred_len=24,
                 d_model=512, n_heads=8, e_layers=3, d_layers=2, dropout=0.05):
        super().__init__()


        self.enc_in = enc_in
        self.dec_in = dec_in
        self.pred_len = pred_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.e_layers = e_layers
        self.d_layers = d_layers
        self.dropout = dropout


        # 编码器（处理多变量输入）
        self.enc_embedding = TokenEmbedding(self.enc_in, self.d_model)
        self.pos_embed = PositionalEncoding(self.d_model)
        self.encoder = nn.ModuleList([EncoderLayer(self.d_model, self.n_heads, self.dropout)
                                      for _ in range(self.e_layers)])

        # 解码器（输入为编码特征 + 目标初始值）
        self.dec_embedding = TokenEmbedding(self.dec_in, self.d_model)
        self.decoder = nn.ModuleList([DecoderLayer(self.d_model, self.n_heads, self.dropout)
                                      for _ in range(self.d_layers)])

        # 输出层（单变量预测）
        self.proj = nn.Linear(self.d_model, 1)  # 输出维度为1

    def forward(self, x_enc, x_dec):
        # 编码器
        enc_out = self.enc_embedding(x_enc)  # [B, L_seq, d_model]
        enc_out = self.pos_embed(enc_out)
        for layer in self.encoder:
            enc_out = layer(enc_out)

        # 解码器
        dec_out = self.dec_embedding(x_dec)  # [B, L_pred, d_model]
        dec_out = self.pos_embed(dec_out)
        for layer in self.decoder:
            dec_out = layer(dec_out, enc_out)

        # 输出
        # print(f'dec_out shape is {dec_out.shape}')
        return self.proj(dec_out[:, -self.pred_len:, :])  # [B, L_pred, 1]






class InformerAlgorithm(BaseAlgorithm):
    """符合BaseAlgorithm接口的GRU实现"""

    def __init__(self,task_id = None):
        super().__init__()
        logger.info(f'==={self.__class__.__name__}===')
        self.algorithm_name = 'informer'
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

        self.preprocessor = PreprocessorFactory.get_preprocessor(self.algorithm_name, task_id=self.task_id)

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

        self.enc_in = self.params.model_params['enc_in']
        self.dec_in = self.params.model_params['dec_in']
        self.output_size = self.params.model_params['output_size']

        self.d_model = self.params.model_params['d_model']
        self.n_heads = self.params.model_params['n_heads']
        self.e_layers = self.params.model_params['e_layers']
        self.d_layers = self.params.model_params['d_layers']
        self.dropout = self.params.model_params['dropout']

        self.batch_size = self.params.training_params['batch_size']
        self.epochs = self.params.training_params['epochs']
        self.learning_rate = self.params.training_params['learning_rate']
        self.patience_counter = self.params.training_params['patience_counter']

        self.hist_len = self.params.data_params['hist_len']
        self.pred_len = self.params.data_params['pred_len']
        self.features = self.params.data_params['features']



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
            "enc_in":self.enc_in,
            "dec_in":self.dec_in,
            "pred_len": self.output_size, # 必须是list
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "e_layers": self.e_layers,
            "d_layers": self.d_layers,
            "dropout":self.dropout
        }
        logger.info(f'param_grid is {param_grid}')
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
                model = MultiInputInformer(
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
                        # batch_X, batch_y = batch_X.permute(dims=(1, 0, 2)).to(self.device), batch_y.to(self.device)
                        batch_X = batch_X.to(self.device)  # [B, L_seq, C_in]
                        batch_y = batch_y.to(self.device)  # [B, L_pred, 1]
                        # 构造解码器输入
                        dec_input = self.create_decoder_input(x_enc=batch_X, pred_len=self.pred_len, target_idx=0)

                        outputs = model(batch_X,dec_input)
                        # print(f'outputs shape is {outputs.shape}')
                        # print(f'batch_y shape is {batch_y.shape}')
                        # batch_y = batch_y.squeeze(dim=-1)
                        loss = criterion(outputs, batch_y)
                        loss.backward()

                        #梯度检查
                        # logger.info(f'start check grad')
                        for param in model.parameters():
                            if param.grad is not None:
                                if torch.isnan(param.grad).any():
                                    logger.warn("NaN detected in gradients!")
                                    break
                                if torch.isinf(param.grad).any():
                                    logger.warn("Inf detected in gradients!")
                                    break
                        # logger.info(f'checked grad')
                        # logger.info(f'start clip grad')
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 梯度裁剪
                        # logger.info(f'start update grad')
                        optimizer.step()

                        # 梯度清零
                        optimizer.zero_grad()

                        train_loss += loss.item() * batch_X.size(0)
                    train_loss /= len(train_loader.dataset)
                    train_loss_list.append(train_loss)



                    # ----------------- 验证阶段 -----------------
                    model.eval()
                    val_loss = 0.0
                    with torch.no_grad():
                        for batch_X, batch_y in val_loader:

                            batch_X = batch_X.to(self.device)  # [B, L_seq, C_in]
                            batch_y = batch_y.to(self.device)  # [B, L_pred, 1]
                            # 构造解码器输入
                            dec_input = self.create_decoder_input(x_enc=batch_X, pred_len=self.pred_len, target_idx=0)
                            outputs = model(batch_X, dec_input)

                            # batch_y = batch_y.squeeze(dim=-1)
                            loss = criterion(outputs, batch_y)
                            val_loss += loss.item() * batch_X.size(0)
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
                        batch_X = batch_X.to(self.device)  # [B, L_seq, C_in]
                        batch_y = batch_y.to(self.device)  # [B, L_pred, 1]
                        # 构造解码器输入
                        dec_input = self.create_decoder_input(x_enc=batch_X, pred_len=self.pred_len, target_idx=0)
                        outputs = model(batch_X, dec_input)
                        outputs = outputs.squeeze(dim=-1).cpu().numpy()
                        # logger.info(f'outputs shape is {outputs.shape}')
                        # tensor转np
                        batch_y = batch_y.squeeze(dim=-1).cpu().numpy()
                        # logger.info(f'batch_y shape is {batch_y.shape}')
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
                # predict pipline 中需要这个参数
                _params['output_size'] = self.output_size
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

    def create_decoder_input(self,x_enc, pred_len, target_idx=0):
        """
        修改说明：
        1. 添加device参数
        2. 确保所有张量创建时指定设备
        3.其实就干了一件事，历史数据最后一个时间点的数据，拼接上未来n-1个点的数据，未来n-1个时间点的数据都是0
        """

        # logger.info(f'x_enc shape is {x_enc.shape}')

        # 取目标变量的最后一个已知值
        last_target = x_enc[:, -1:, target_idx].unsqueeze(-1)  # [B, seq_len, input_dim]

        # logger.info(f'last_target shape is {last_target.shape}')
        # 其他特征使用零填充（与输入设备一致）
        other_feat = torch.zeros(x_enc.size(0), pred_len - 1, x_enc.size(2) - 1,
                                 device=self.device)  # 关键修改
        # logger.info(f'other_feat shape is {other_feat.shape}')
        # logger.info(f'other_feat[..., :1] shape is {other_feat[..., :1].shape}')
        # 拼接成解码器输入,最外层cat，按照时间维度拼接
        dec_input = torch.cat([
            torch.cat([last_target, x_enc[:, -1:, 1:]], dim=-1),  # 初始时刻 所有特征最后一个时刻[64, 1, 10] 如30输出步长
            torch.cat([torch.zeros_like(other_feat[..., :1], device=self.device),  # 这里写的太绕了，实际上就是未来的目标特征(torch.zeros_like(other_feat[..., :1])和其余特征(other_feat)，
                       # (接上)在特征维度拼接，因为未来不知道，所以值都是0。输出步长减去1个长度，为29个时间长度，[64, 29, 10]，这一步做的是1 + 9 = 10
                       other_feat], dim=-1)
        ], dim=1) # 在时间维度拼接 [64, 1, 10] + [64, 29, 10] ，输出30输出步长

        # logger.info(f'dec_input shape is {dec_input.shape}')
        # print(f'dec_input is {dec_input}')
        return dec_input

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

        """生成预测结果"""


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
        # df = feature_service.fetch_prediction_data_(area_code=area_code)
        df = feature_service.fetch_prediction_data_ys(area_code=area_code, start_date=start_date, end_date=end_date,
                                                       hist_len=self.hist_len, pred_len=self.pred_len)

        df = df[-self.hist_len:]
        print(f'ori current df is {df}')
        # 保证和训练数据字段顺序一致
        df = df[self.features]
        df = clean_dataset(df=df,feature=self.features)
        # print(f'ori current df is {df}')
        # 标准化
        current_data = scaler_features.transform(df)
        # print(f'scaler current df is {current_data}')
        # 取hist_len条数据
        # current_data = current_data[:self.hist_len]
        # print(f'ori current df is {df.columns}')
        current_data = np.expand_dims(a=current_data, axis=0)
        # current_data = np.random.randint(3,5,(60,1,10))
        logger.info(f'current_data shape is {current_data.shape}')

        input_tensor = torch.tensor(data=current_data, dtype=torch.float32).to(self.device)
        dec_input = self.create_decoder_input(x_enc=input_tensor, pred_len=self.pred_len, target_idx=0)
        # 执行预测
        model.eval()

        with torch.no_grad():
            preds = model(input_tensor,dec_input).squeeze(dim=-1).cpu().numpy()[0]

        # 预测结果反标准化
        preds = scaler_target.inverse_transform(preds.reshape(-1, 1)).flatten()

        t2 = time.time()
        # logger.info(f'inference cost avg time is : {(t2 - t1) / len(self.all_params)}s')

        start_date, end_date = check_time(start_date=start_date, end_date=end_date,check=False)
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




    def save_model(self, model_path: str,model:MultiInputInformer):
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
                "pred_len": model.pred_len,
                "d_model": model.d_model,
                "n_heads": model.n_heads,
                "e_layers": model.e_layers,
                "d_layers": model.d_layers,
                "dropout": model.dropout
            }
        }, model_path)
        logger.info(f'save model path {model_path}')

    @classmethod
    def load_model(cls, model_path: str) -> "InformerAlgorithm":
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
        instance.model = MultiInputInformer(
            enc_in=checkpoint["config"]["enc_in"],
            dec_in=checkpoint["config"]["dec_in"],
            pred_len=checkpoint["config"]["pred_len"],
            d_model=checkpoint["config"]["d_model"],
            n_heads=checkpoint["config"]["n_heads"],
            e_layers=checkpoint["config"]["e_layers"],
            d_layers=checkpoint["config"]["d_layers"],
            dropout=checkpoint["config"]["dropout"]
        ).to(instance.device)

        # 加载参数
        instance.model.load_state_dict(checkpoint["model_state"])
        instance.scaler_features = checkpoint["scaler_features"]
        instance.scaler_target = checkpoint["scaler_target"]
        logger.info(f'load model over')
        return instance

