from pydantic import BaseModel
from datetime import datetime
from typing import List,Union


class TPRequest(BaseModel):
    area_code : str
    algorithms: List[str] = ["gru","lstm","rnn","informer","tcn_gru","seq2seq","eseq2seq","prophet"]
    output_format: str = "json"


class TrainRequest(BaseModel):
    secret: str
    task_id : str
    area_code : str
    start_time: str
    end_time: str
    algorithms: list

class PredictRequest(BaseModel):
    secret: str
    task_id : str
    area_code : str
    start_time: str
    end_time: str
    algorithms: list

class ProphetRequest(BaseModel):
    data: list
    output_size: int = 30
    freq: str = 'D'
    changepoint_prior_scale: float = 0.005
    changepoint_range: float = 0.8
    seasonality_mode: str = 'multiplicative'
    yearly_seasonality: bool = True
    weekly_seasonality: bool = True
    daily_seasonality: bool = False
    seasonality_prior_scale: float = 8.0



class TSMCodeRequest(BaseModel):

    start_time: str
    end_time: str


class GetMeterNum(BaseModel):

    area_code : str


class GetBestParam(BaseModel):

    area_code : str