# -*- coding: utf-8 -*-
import traceback

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score,mean_absolute_percentage_error
import joblib
import yaml
from pathlib import Path
import sys
import os
import re
import uvicorn
from fastapi import APIRouter,UploadFile,File,Depends, HTTPException,Request
from fastapi.security import APIKeyHeader
from starlette.status import HTTP_401_UNAUTHORIZED, HTTP_403_FORBIDDEN
from ipaddress import ip_network, ip_address
# 轻量级，灵活
router = APIRouter()


PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
PROJECT_DIR = os.path.join(PROJECT_DIR, '')
print(f'========PROJECT_DIR  is {PROJECT_DIR}=======')
sys.path.append(PROJECT_DIR)

from utils.logger_util import LoggerUtil
logger = LoggerUtil.get_logger(__name__)

from pydantic import BaseModel
from typing import List


MODEL_PATH = os.path.join(PROJECT_DIR,'models/lightgbm_model.pkl')
DATA_DIR = os.path.join(PROJECT_DIR,'data/traffic_data')
SECRET_TOKEN = 'BY&k@zAmeV7P'

config_path = os.path.join(PROJECT_DIR, 'configs/data.yaml')
with open(config_path, 'r', encoding='utf-8') as f:
    raw_config = yaml.safe_load(f)
allowed_ip = os.getenv('ALLOWED_IP')
logger.info(f'add new allowd ip is {allowed_ip}')
ALLOWED_NETWORKS = raw_config['allows_ip']
if allowed_ip:
    ALLOWED_NETWORKS.append(allowed_ip)



# 验证 API Key
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str = Depends(api_key_header)):
    if not api_key or api_key != SECRET_TOKEN:
        # raise HTTPException(
        #     status_code=HTTP_401_UNAUTHORIZED,
        #     detail="无效的 API Key",
        #     headers={"WWW-Authenticate": "API-Key"},
        # )
        return False
    return True


# IP 白名单验证
async def ip_whitelist(request: Request):
    client_ip = request.client.host
    logger.info(f'client_ip is {client_ip}')
    for ip_range in ALLOWED_NETWORKS:
        if ip_address(client_ip) in ip_network(ip_range.strip()):
            return True
    # raise HTTPException(
    #     status_code=HTTP_403_FORBIDDEN,
    #     detail=f"IP地址 {client_ip} 未授权访问",
    # )
    return False

class InferRequest(BaseModel):
    deviceId : str
    data: dict


# @router.post("/api/v1/trafficDataAnalys/inference")
# def inference(request:InferRequest,ip_valid: bool = Depends(ip_whitelist),key_valid: bool = Depends(verify_api_key)):
#
#     if not ip_valid:
#         return {"code": "500", "message": "ip not in whitelist", "data": {}}
#
#     if not key_valid:
#         return {"code": "500", "message": "invalid api key", "data": {}}
#
#     try:
#
#         device_id = request.deviceId
#
#         logger.info(f'device_id is {device_id}')
#         _data = request.data
#         logger.info(f'_data is {_data}')
#         time = _data.get("time")
#         inlet_pres = float(_data.get("inletPres"))
#         outlet_pres = float(_data.get("outletPres"))
#         resist_open = float(_data.get("resistOpen"))
#
#         logger.info(f'inlet_pres is {inlet_pres}')
#         logger.info(f'outlet_pres is {outlet_pres}')
#         logger.info(f'resist_open is {resist_open}')
#         feature = [[inlet_pres,outlet_pres,resist_open]]
#
#         model = joblib.load(MODEL_PATH)
#         logger.info(f'load model')
#         target = model.predict(feature)[0]
#         target = round(target,4)
#         logger.info(f'target is {target}')
#         return_data = {"deviceId":device_id,"time":time,"currentTraffic":target}
#         return {"code": "200", "message": "success", "data": return_data}
#     except Exception as e:
#         logger.error(f'error is {e}')
#         return {"code": "500", "message": "failed", "data": {}}




@router.post("/api/v1/trafficDataAnalys/inference")
def inference(request:InferRequest):



    try:

        device_id = request.deviceId

        logger.info(f'device_id is {device_id}')
        _data = request.data
        logger.info(f'_data is {_data}')
        time = _data.get("time")
        inlet_pres = float(_data.get("inletPres"))
        outlet_pres = float(_data.get("outletPres"))
        resist_open = float(_data.get("resistOpen"))

        logger.info(f'inlet_pres is {inlet_pres}')
        logger.info(f'outlet_pres is {outlet_pres}')
        logger.info(f'resist_open is {resist_open}')
        feature = [[inlet_pres,outlet_pres,resist_open]]

        model = joblib.load(MODEL_PATH)
        logger.info(f'load model')
        target = model.predict(feature)[0]
        target = round(target,4)
        logger.info(f'target is {target}')
        return_data = {"deviceId":device_id,"time":time,"currentTraffic":target}
        return {"code": "200", "message": "success", "data": return_data}
    except Exception as e:
        logger.error(f'error is {e}')
        return {"code": "500", "message": "failed", "data": {}}


@router.post("/api/v1/trafficDataAnalys/train")
async def train(files: List[UploadFile] = File(...)):

    # 保存数据
    for file in files:
        fn = file.filename
        if not os.path.exists(DATA_DIR):
            os.mkdir(DATA_DIR)

        file_ext = os.path.splitext(file.filename)[1].lower()
        logger.info(f'file_ext is {file_ext}')
        if file_ext == '.txt':
            save_file = os.path.join(DATA_DIR, fn)
            logger.info(f'save_file is {save_file}')

            with open(save_file, 'wb') as f:
                content = await file.read()
                f.write(content)


    data_list = []
    try:

        # 读取数据

        for file in os.listdir(DATA_DIR):
            data_path = os.path.join(DATA_DIR,file)
            # print(f'data_path is {data_path}')
            with open(data_path, 'rb') as file:
                text_data = file.read()

            text_data = text_data.decode(encoding='utf-8', errors='ignore')

            # print(f'text_data is {text_data}')
            # 处理文本数据
            lines = text_data.strip().split('\n')  # 按行分割

            for line in lines:
                # 使用正则表达式提取所需字段
                in_pressure = re.search(r'进口压力\[([\d.]+)\]', line)
                out_pressure = re.search(r'出口压力\[([\d.]+)\]', line)
                resistance = re.search(r'电阻开度\[([\d.]+)\]', line)
                flow = re.search(r'当前流量\[([\d.]+)\]', line)

                # 提取时间戳（可选）
                timestamp = re.match(r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}:\d{3})', line)

                if in_pressure and out_pressure and resistance and flow:
                    row = {
                        'timestamp': timestamp.group(1) if timestamp else None,
                        '进口压力': float(in_pressure.group(1)),
                        '出口压力': float(out_pressure.group(1)),
                        '电阻开度': float(resistance.group(1)),
                        '当前流量': float(flow.group(1))
                    }
                    data_list.append(row)
    except Exception as e:
        logger.info(f'save data error : {traceback.format_exc()}')
        return {"code":"500","message":"报错数据错误","data":{}}


    try:
        # 创建DataFrame
        df = pd.DataFrame(data_list)
        print(f'df is {df}')
        feature_list = ['进口压力','出口压力','电阻开度']
        target = '当前流量'
        X = df[feature_list]
        y = df[target]

        # 3. 划分训练集、验证集、测试集
        _X_train, X_test, _y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42,shuffle=True
        )
        X_train, X_val, y_train, y_val = train_test_split(
            _X_train, _y_train, test_size=0.2, random_state=42,shuffle=True
        )

        logger.info(f'train data length is {len(X_train)}')
        logger.info(f'val data length is {len(X_val)}')
        logger.info(f'test data length is {len(X_test)}')

        # 4. 创建LightGBM数据集
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val)
        test_data = lgb.Dataset(X_test, label=y_test)

        # 5. 设置模型参数
        params = {
            'objective': 'regression',    # 回归任务
            'metric': 'l2',               # 使用MSE作为评估指标
            'boosting_type': 'gbdt',      # 梯度提升决策树
            'num_leaves': 31,             # 叶子节点数
            'learning_rate': 0.05,        # 学习率
            'feature_fraction': 0.9,      # 特征采样比例
            'bagging_fraction': 0.8,      # 数据采样比例
            'bagging_freq': 5,            # 每5次迭代执行bagging
            'verbose': -1                 # 不输出训练过程
        }

        # 6. 训练模型
        model = lgb.train(params,
                         train_data,
                         num_boost_round=1000,
                         valid_sets=[val_data],
                         callbacks=[
                             lgb.early_stopping(stopping_rounds=50),  # 早停法
                             lgb.log_evaluation(period=100)          # 每100轮输出一次
                         ])

        joblib.dump(model,filename=MODEL_PATH)

        # 7. 模型预测
        y_pred = model.predict(X_test, num_iteration=model.best_iteration)

        # 8. 评估模型
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        mape = mean_absolute_percentage_error(y_true=y_test, y_pred=y_pred)
        r2 = r2_score(y_test, y_pred)

        metrics = {"rmse":rmse,"mae":mae,"mape":mape,"r2":r2}
        return {"code": "200", "message": "success", "data": metrics}

    except Exception as e:
        logger.info(f'model train error is : {traceback.format_exc()}')
        metrics = {"rmse": 0, "mae": 0, "mape": 0, "r2": 0}
        return {"code": "500", "message": "模型训练错误", "data": metrics}




if __name__ == '__main__':

    uvicorn.run(router, host="0.0.0.0", port=6031)


