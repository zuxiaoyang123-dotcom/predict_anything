import time
import math

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from datetime import datetime,timedelta
from typing import List, Dict,Union
from itertools import product
import traceback
import threading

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

from .encoder import Encoder, EncoderLayer, ConvLayer, EncoderStack
from .decoder import Decoder, DecoderLayer
from .attn import FullAttention, ProbAttention, AttentionLayer
from .embed import DataEmbedding

# 全局锁，用于同步CUDA操作
cuda_lock = threading.Lock()


class InformerModel(nn.Module):
    def __init__(self, enc_in, dec_in, c_out=1, pred_len=30,
                  d_model=512, n_heads=8, e_layers=3, d_layers=2, d_ff=512,dropout=0.0,
                 factor=5,attn='prob', embed='timeF', freq='d', activation='gelu',
                 output_attention=False, distil=True, mix=True,
                 device=torch.device('cuda:0')):
        super(InformerModel, self).__init__()

        self.enc_in = enc_in
        self.dec_in = dec_in
        self.c_out = c_out
        self.pred_len = pred_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.e_layers = e_layers
        self.d_layers = d_layers
        self.d_ff = d_ff
        self.dropout = dropout


        self.attn = attn
        self.output_attention = output_attention

        # Encoding
        self.enc_embedding = DataEmbedding(self.enc_in, self.d_model, embed, freq, self.dropout)
        self.dec_embedding = DataEmbedding(self.dec_in, self.d_model, embed, freq, self.dropout)
        # Attention
        Attn = ProbAttention if attn == 'prob' else FullAttention
        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(Attn(False, factor, attention_dropout=self.dropout, output_attention=output_attention),
                                   self.d_model, self.n_heads, mix=False),
                    self.d_model,
                    d_ff,
                    dropout=self.dropout,
                    activation=activation
                ) for l in range(e_layers)
            ],
            [
                ConvLayer(
                    self.d_model
                ) for l in range(e_layers - 1)
            ] if distil else None,
            norm_layer=torch.nn.LayerNorm(self.d_model)
        )
        # Decoder
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(Attn(True, factor, attention_dropout=self.dropout, output_attention=False),
                                   self.d_model, self.n_heads, mix=mix),
                    AttentionLayer(FullAttention(False, factor, attention_dropout=self.dropout, output_attention=False),
                                   self.d_model, self.n_heads, mix=False),
                    self.d_model,
                    d_ff,
                    dropout=self.dropout,
                    activation=activation,
                )
                for l in range(self.d_layers)
            ],
            norm_layer=torch.nn.LayerNorm(self.d_model)
        )
        # self.end_conv1 = nn.Conv1d(in_channels=label_len+out_len, out_channels=out_len, kernel_size=1, bias=True)
        # self.end_conv2 = nn.Conv1d(in_channels=d_model, out_channels=c_out, kernel_size=1, bias=True)
        self.projection = nn.Linear(self.d_model, self.c_out, bias=True)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec,
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None):
        # print(f'x_enc shape is {x_enc.shape}')
        # print(f'x_mark_enc shape is {x_mark_enc.shape}')
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        # print(f'enc_out shape is {enc_out.shape}')
        enc_out, attns = self.encoder(enc_out, attn_mask=enc_self_mask)
        # print(f'x_dec shape is {x_dec.shape}')
        # print(f'x_mark_dec shape is {x_mark_dec.shape}')
        dec_out = self.dec_embedding(x_dec, x_mark_dec)
        dec_out = self.decoder(dec_out, enc_out, x_mask=dec_self_mask, cross_mask=dec_enc_mask)
        dec_out = self.projection(dec_out)

        # dec_out = self.end_conv1(dec_out)
        # dec_out = self.end_conv2(dec_out.transpose(2,1)).transpose(1,2)
        if self.output_attention:
            return dec_out[:, -self.pred_len:, :], attns
        else:
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]


class InformerStack(nn.Module):
    def __init__(self, enc_in, dec_in, c_out, seq_len, label_len, out_len,
                 factor=5, d_model=512, n_heads=8, e_layers=[3, 2, 1], d_layers=2, d_ff=512,
                 dropout=0.0, attn='prob', embed='fixed', freq='h', activation='gelu',
                 output_attention=False, distil=True, mix=True,
                 device=torch.device('cuda:0')):
        super(InformerStack, self).__init__()
        self.pred_len = out_len
        self.attn = attn
        self.output_attention = output_attention

        # Encoding
        self.enc_embedding = DataEmbedding(enc_in, d_model, embed, freq, dropout)
        self.dec_embedding = DataEmbedding(dec_in, d_model, embed, freq, dropout)
        # Attention
        Attn = ProbAttention if attn == 'prob' else FullAttention
        # Encoder

        inp_lens = list(range(len(e_layers)))  # [0,1,2,...] you can customize here
        encoders = [
            Encoder(
                [
                    EncoderLayer(
                        AttentionLayer(
                            Attn(False, factor, attention_dropout=dropout, output_attention=output_attention),
                            d_model, n_heads, mix=False),
                        d_model,
                        d_ff,
                        dropout=dropout,
                        activation=activation
                    ) for l in range(el)
                ],
                [
                    ConvLayer(
                        d_model
                    ) for l in range(el - 1)
                ] if distil else None,
                norm_layer=torch.nn.LayerNorm(d_model)
            ) for el in e_layers]
        self.encoder = EncoderStack(encoders, inp_lens)
        # Decoder
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(Attn(True, factor, attention_dropout=dropout, output_attention=False),
                                   d_model, n_heads, mix=mix),
                    AttentionLayer(FullAttention(False, factor, attention_dropout=dropout, output_attention=False),
                                   d_model, n_heads, mix=False),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for l in range(d_layers)
            ],
            norm_layer=torch.nn.LayerNorm(d_model)
        )
        # self.end_conv1 = nn.Conv1d(in_channels=label_len+out_len, out_channels=out_len, kernel_size=1, bias=True)
        # self.end_conv2 = nn.Conv1d(in_channels=d_model, out_channels=c_out, kernel_size=1, bias=True)
        self.projection = nn.Linear(d_model, c_out, bias=True)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec,
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None):
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=enc_self_mask)

        dec_out = self.dec_embedding(x_dec, x_mark_dec)
        dec_out = self.decoder(dec_out, enc_out, x_mask=dec_self_mask, cross_mask=dec_enc_mask)
        dec_out = self.projection(dec_out)

        # dec_out = self.end_conv1(dec_out)
        # dec_out = self.end_conv2(dec_out.transpose(2,1)).transpose(1,2)
        if self.output_attention:
            return dec_out[:, -self.pred_len:, :], attns
        else:
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]



class OriInformerAlgorithm(BaseAlgorithm):


    def __init__(self,task_id = None):


        super().__init__()

        logger.info(f'==={self.__class__.__name__}===')
        self.algorithm_name = 'ori_informer'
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
        self.scaler_mask = None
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
        self.c_out = self.params.model_params['c_out']

        self.d_model = self.params.model_params['d_model']
        self.n_heads = self.params.model_params['n_heads']
        self.e_layers = self.params.model_params['e_layers']
        self.d_layers = self.params.model_params['d_layers']
        self.d_ff = self.params.model_params['d_ff']
        self.dropout = self.params.model_params['dropout']

        self.batch_size = self.params.training_params['batch_size']
        self.epochs = self.params.training_params['epochs']
        self.learning_rate = self.params.training_params['learning_rate']
        self.patience_counter = self.params.training_params['patience_counter']

        self.hist_len = self.params.data_params['hist_len']
        self.label_len = self.params.data_params['label_len']
        self.pred_len = self.params.data_params['pred_len']
        self.features = self.params.data_params['features']
        self.mask_features = self.params.data_params['mask']

    def load_config(self, config_path:str):
        """加载配置文件"""

        return ConfigLoader().load(algorithm_name=config_path)

    import matplotlib.pyplot as plt
    def train(self, area_code: str, hist_start_date: Union[datetime, str], hist_end_date: Union[datetime, str]):

        logger.info(f'===train===')

        """模型训练流程"""

        # 数据加载与预处理
        train_dataset, val_dataset, self.test_dataset, self.scaler_features, self.scaler_mask,self.scaler_target = self.preprocessor.process(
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
            "c_out": self.c_out,
            "pred_len": self.output_size,  # 必须是list
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "e_layers": self.e_layers,
            "d_layers": self.d_layers,
            "d_ff": self.d_ff,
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



                # # 如果问题持续，尝试重置设备
                # if torch.cuda.is_available():
                #     torch.cuda.reset_peak_memory_stats()
                #     torch.cuda.reset_accumulated_memory_stats()

                model = InformerModel(
                    **params
                )
                logger.info(f'self.device is {self.device}')
                model = model.to(self.device)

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
                    for batch_x_enc,batch_x_mark,batch_y_dec,batch_y_mark,batch_y in train_loader:

                        dec_inp = torch.zeros([batch_y_dec.shape[0], self.pred_len, batch_y_dec.shape[-1]])
                        dec_inp = torch.cat([batch_y_dec[:, -self.label_len:, :], dec_inp], dim=1)
                        batch_x = batch_x_enc.to(self.device)
                        batch_x_mark = batch_x_mark.to(self.device)
                        dec_inp = dec_inp.to(self.device)
                        batch_y_mark = batch_y_mark.to(self.device)
                        batch_y = batch_y.to(self.device)
                        optimizer.zero_grad()
                        # logger.info(f'batch_x shape is {batch_x.shape}')
                        # logger.info(f'batch_x_mark shape is {batch_x_mark.shape}')
                        # logger.info(f'dec_inp shape is {dec_inp.shape}')
                        # logger.info(f'batch_y_mark shape is {batch_y_mark.shape}')
                        outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                        outputs = outputs.squeeze(dim=-1)
                        y = batch_y.squeeze(dim=-1)
                        # logger.info(f'outputs shape is {outputs.shape}')
                        # logger.info(f'y shape is {y.shape}')
                        # plt.plot(y.numpy()[0])
                        # plt.plot(outputs.detach().numpy()[0])
                        # plt.savefig('./train.png')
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
                        train_loss += loss.item() * batch_x_enc.size(0)
                    train_loss /= len(train_loader.dataset)
                    train_loss_list.append(train_loss)



                    # ----------------- 验证阶段 -----------------
                    model.eval()
                    val_loss = 0.0
                    with torch.no_grad():
                        for batch_x_enc,batch_x_mark,batch_y_dec,batch_y_mark,batch_y in val_loader:
                            # print(f'batch_enc shape is {batch_enc.shape}')

                            dec_inp = torch.zeros([batch_y_dec.shape[0], self.pred_len, batch_y_dec.shape[-1]])
                            dec_inp = torch.cat([batch_y_dec[:, -self.label_len:, :], dec_inp], dim=1)
                            batch_x = batch_x_enc.to(self.device)
                            batch_x_mark = batch_x_mark.to(self.device)
                            dec_inp = dec_inp.to(self.device)
                            batch_y_mark = batch_y_mark.to(self.device)
                            batch_y = batch_y.to(self.device)
                            # logger.info(f'batch_x shape is {batch_x.shape}')
                            # logger.info(f'batch_x_mark shape is {batch_x_mark.shape}')
                            # logger.info(f'dec_inp shape is {dec_inp.shape}')
                            # logger.info(f'batch_y_mark shape is {batch_y_mark.shape}')
                            outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                            outputs = outputs.squeeze(dim=-1)
                            batch_y = batch_y.squeeze(dim=-1)
                            # print(f'batch_y is {batch_y[0]}')
                            # print(f'outputs is {outputs[0]}')
                            # plt.plot(batch_y.numpy()[0])
                            # plt.plot(outputs.detach().numpy()[0])
                            # plt.savefig('./val.png')
                            loss = criterion(outputs, batch_y)
                            val_loss += loss.item() * batch_x_enc.size(0)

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
                    for batch_x_enc,batch_x_mark,batch_y_dec,batch_y_mark,batch_y in test_loader:

                        dec_inp = torch.zeros([batch_y_dec.shape[0], self.pred_len, batch_y_dec.shape[-1]])
                        dec_inp = torch.cat([batch_y_dec[:, -self.label_len:, :], dec_inp], dim=1)
                        batch_x = batch_x_enc.to(self.device)
                        batch_x_mark = batch_x_mark.to(self.device)
                        dec_inp = dec_inp.to(self.device)
                        batch_y_mark = batch_y_mark.to(self.device)
                        batch_y = batch_y.to(self.device)

                        # logger.info(f'batch_x shape is {batch_x.shape}')
                        # logger.info(f'batch_x_mark shape is {batch_x_mark.shape}')
                        # logger.info(f'dec_inp shape is {dec_inp.shape}')
                        # logger.info(f'batch_y_mark shape is {batch_y_mark.shape}')
                        outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                        outputs = outputs.squeeze(dim=-1)
                        outputs = outputs.cpu()
                        logger.info(f'outputs shape is {outputs.shape}')
                        # tensor转np
                        batch_y = batch_y.squeeze(dim=-1).cpu().numpy()

                        # plt.plot(batch_y[0])
                        # plt.plot(outputs.detach().numpy()[0])
                        # plt.savefig('./test.png')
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


    def _load_feature_config(self):
        import yaml
        """加载特征配置文件"""
        config_path = os.path.join(PROJECT_DIR,'configs/feature.yaml')
        try:
            with open(config_path, encoding='utf-8') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            logger.error(f"特征配置文件未找到：{config_path}")
            return {}
        except Exception as e:
            logger.error(f"配置文件解析失败：{str(e)}")
            return {}
    # TODO 修改获取实时数据方式

    def predict(self, area_code, start_date, end_date) -> List[Dict]:

        # area_code 赋值给 self.task_id
        if not self.task_id:
            logger.info(f'self.task_id 未传入!把area_code 赋值给 self.task_id')
            self.task_id = area_code

        logger.info(f'enter method predict')

        """生成预测结果"""
        start_date, end_date = check_time(start_date=start_date, end_date=end_date)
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
        scaler_mask = algor_inst.scaler_mask

        t1 = time.time()
        # 实时历史数据
        feature_service = FeatureService()
        df = feature_service.fetch_prediction_data_ys(area_code=area_code, start_date=start_date, end_date=end_date,
                                                      hist_len=self.hist_len, pred_len=self.pred_len)

        df = clean_dataset(df=df, feature=self.features)

        df1 = df[-self.hist_len:]
        print(f'df1 is {df}')
        # 历史mask
        df_x_enc_mask = df1[self.mask_features]
        # 保证和训练数据字段顺序一致
        df1 = df1[self.features]


        # 标准化
        _x_enc_mask = scaler_mask.transform(df_x_enc_mask)
        _x_enc = scaler_features.transform(df1)



        # (1, 60, n)
        x_enc_mask = np.expand_dims(a=_x_enc_mask, axis=0)
        x_enc = np.expand_dims(a=_x_enc, axis=0)
        logger.info(f'x_enc_mask shape is {x_enc_mask.shape}')
        logger.info(f'x_enc shape is {x_enc.shape}')

        x_enc_mask = torch.tensor(data=x_enc_mask, dtype=torch.float32).to(self.device)
        x_enc = torch.tensor(data=x_enc, dtype=torch.float32).to(self.device)

        # 实时未来数据 取未来n天数据

        _config = self._load_feature_config()

        current_date = _config.get('today')

        logger.info(f'predict current_date is {current_date}')
        logger.info(f'self.pred_len is {self.pred_len}')
        train_start_date = (datetime.strptime(current_date, '%Y%m%d') - timedelta(days=self.label_len)).strftime(
            '%Y%m%d')
        train_end_date = (datetime.strptime(current_date, '%Y%m%d') + timedelta(days=self.pred_len - 1)).strftime(
            '%Y%m%d')
        logger.info(f'train_start_date is {train_start_date}')
        logger.info(f'train_end_date is {train_end_date}')
        df2 = feature_service.fetch_lgb_prediction_data_(area_code=area_code, start_date=train_start_date,
                                                         end_date=train_end_date)

        print(f'df2 is {df2}')
        # 历史加未来mask
        df_y_dec_mask = df2[self.mask_features]
        print(f'df_y_dec_mask is {df_y_dec_mask}')

        _y_dec_mask = scaler_mask.transform(df_y_dec_mask)
        y_dec_mask = np.expand_dims(a=_y_dec_mask, axis=0)
        y_dec_mask = torch.tensor(data=y_dec_mask, dtype=torch.float32).to(self.device)
        logger.info(f'y_dec_mask shape is {y_dec_mask.shape}')

        # 未来补0
        dec_inp = torch.zeros([x_enc.shape[0], self.pred_len, x_enc.shape[-1]])
        y_dec = torch.cat([x_enc[:, -self.label_len:, :], dec_inp], dim=1).to(
            self.device)

        logger.info(f'y_dec shape is {y_dec.shape}')
        # 执行预测
        model.eval()
        with torch.no_grad():
            preds = model(x_enc,x_enc_mask,y_dec,y_dec_mask).cpu().numpy()[0]

        # 预测结果反标准化
        logger.info(f'preds shape is {preds.shape}')
        preds = scaler_target.inverse_transform(preds.reshape(-1, 1)).flatten()

        t2 = time.time()
        # logger.info(f'inference cost avg time is : {(t2 - t1) / len(self.all_params)}s')

        # 时间过滤
        start_date, end_date = check_time(start_date=start_date, end_date=end_date, check=False)

        # 生成日期标签
        date_labels = [
            (start_date + timedelta(days=i))
            for i in range(self.pred_len)
        ]

        logger.info(f'date_labels is {date_labels}')

        # 时间过滤
        df = pd.DataFrame({'date': date_labels, 'value': preds})
        # logger.info(f'ori df is \n{df}')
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

    def save_model(self, model_path: str,model:InformerModel):
        """保存模型和预处理参数"""

        #config 中必须加入__init__中每一个参数
        if os.path.exists(model_path):
            os.remove(model_path)
            logger.info(f'remove model path {model_path}')

        torch.save({
            "model_state": model.state_dict(),
            "scaler_features": self.scaler_features,
            "scaler_mask": self.scaler_mask,
            "scaler_target": self.scaler_target,
            "config": {
                "enc_in": model.enc_in,
                "dec_in": model.dec_in,
                "c_out": model.c_out,
                "pred_len": model.pred_len,
                "d_model": model.d_model,
                "n_heads": model.n_heads,
                "e_layers": model.e_layers,
                "d_layers": model.d_layers,
                "d_ff": model.d_ff,
                "dropout": model.dropout
            }
        }, model_path)
        logger.info(f'save model path {model_path}')
    @classmethod
    def load_model(cls, model_path: str) -> "OriInformerAlgorithm":
        logger.info(f'start load model')
        """加载预训练模型"""
        instance = cls()
        checkpoint = torch.load(model_path)

        # 重建模型结构,必须加载__init__中每一个参数
        instance.model = InformerModel(
            enc_in=checkpoint["config"]["enc_in"],
            dec_in=checkpoint["config"]["dec_in"],
            c_out=checkpoint["config"]["c_out"],
            pred_len=checkpoint["config"]["pred_len"],
            d_model=checkpoint["config"]["d_model"],
            n_heads=checkpoint["config"]["n_heads"],
            e_layers=checkpoint["config"]["e_layers"],
            d_layers=checkpoint["config"]["d_layers"],
            d_ff=checkpoint["config"]["d_ff"],
            dropout=checkpoint["config"]["dropout"],
        ).to(instance.device)

        # 加载参数
        instance.model.load_state_dict(checkpoint["model_state"])
        instance.scaler_features = checkpoint["scaler_features"]
        instance.scaler_mask = checkpoint["scaler_mask"]
        instance.scaler_target = checkpoint["scaler_target"]
        logger.info(f'load model over')
        return instance

