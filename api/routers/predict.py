import traceback

from fastapi import APIRouter,BackgroundTasks,FastAPI, Request, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
import ipaddress
import uvicorn
from concurrent.futures import ThreadPoolExecutor
import asyncio
import yaml
from pathlib import Path
import sys
import os
import torch
from datetime import datetime

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
PROJECT_DIR = os.path.join(PROJECT_DIR, '')
print(f'========PROJECT_DIR  is {PROJECT_DIR}=======')
sys.path.append(PROJECT_DIR)



from api.schemas.request import TPRequest,TrainRequest,PredictRequest,TSMCodeRequest,GetMeterNum,GetBestParam
from utils.algorithm_utils import get_map_code,create_map_code,create_ts_simi_code,get_meter,get_best_param
from utils.logger_util import LoggerUtil
logger = LoggerUtil.get_logger(__name__)

SECRET_KEY = "BY&k@zAmeV7P"

# 轻量级，灵活
# router = APIRouter()
# 完整，效率低
router = FastAPI()
# origins = ["https://192.168.1.5:5500","http://192.168.1.5","http://192.168.3.20"]
origins = ["*"]
# router.add_middleware(
#         CORSMiddleware,
#         allow_origins=origins,  # 明确指定允许的源
#         allow_credentials=True,
#         allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],  # 明确允许的方法
#         allow_headers=["Content-Type", "Authorization", "Accept"],  # 明确允许的头部
#         expose_headers=["Content-Range", "X-Total-Count"],  # 允许浏览器访问的特定响应头
#         max_age=86400,  # 预检请求缓存24小时
#     )

router.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# IP白名单
# 配置允许的IP网段（支持CIDR表示法）
# ALLOWED_NETWORKS = [
#     "202.75.217.80/28",  # 公网
#     "202.85.217.80/28",  # 公网
#     "43.255.203.150/32",  # 内网
#     "192.168.2.200",  # 单个IP地址
#     "192.168.2.145",  # 单个IP地址
#     "192.168.2.79",  # 单个IP地址
#     "124.42.50.45",  # 单个IP地址
#     "127.0.0.1/32"  # 本地环回地址
# ]

config_path = os.path.join(PROJECT_DIR, 'configs/data.yaml')
with open(config_path, 'r', encoding='utf-8') as f:
    raw_config = yaml.safe_load(f)
allowed_ip = os.getenv('ALLOWED_IP')
logger.info(f'add new allowd ip is {allowed_ip}')
ALLOWED_NETWORKS = raw_config['allows_ip']
if allowed_ip:
    ALLOWED_NETWORKS.append(allowed_ip)

logger.info(f'ALLOWED_NETWORKS is {ALLOWED_NETWORKS}')
# 将CIDR字符串转换为IP网络对象
allowed_networks = [ipaddress.ip_network(cidr) for cidr in ALLOWED_NETWORKS]


# @router.middleware("http")
# async def ip_whitelist_middleware(request: Request, call_next):
#     """
#     IP白名单中间件
#     只允许特定IP网段访问
#     """
#     # 获取客户端真实IP（考虑代理情况）
#     client_ip = get_client_ip(request)
#
#     # 验证IP地址格式
#     try:
#         ip = ipaddress.ip_address(client_ip)
#         logger.info(f'ip is {ip}')
#     except ValueError:
#         raise HTTPException(
#             status_code=status.HTTP_400_BAD_REQUEST,
#             detail=f"Invalid IP address: {client_ip}"
#         )
#
#     # 检查IP是否在任一允许的网络中
#     if not any(ip in network for network in allowed_networks):
#         raise HTTPException(
#             status_code=status.HTTP_403_FORBIDDEN,
#             detail=f"Access denied for IP: {client_ip}"
#         )
#     # IP验证通过，继续处理请求
#     response = await call_next(request)
#     return response




def get_client_ip(request: Request) -> str:
    """
    获取客户端真实IP（考虑代理情况）
    优先级: X-Forwarded-For > X-Real-IP > 直接连接IP
    """
    # 如果有多个代理，X-Forwarded-For会是 client, proxy1, proxy2...
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        # 取第一个IP（原始客户端）
        client_ip = forwarded.split(",")[0].strip()
        # logger.info(f'client_ip is {client_ip}')
        return client_ip

    real_ip = request.headers.get("X-Real-IP")
    if real_ip:
        # logger.info(f'real_ip is {real_ip}')
        return real_ip

    # 没有代理头信息，使用直接连接的IP
    return request.client.host if request.client else "0.0.0.0"





import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
import pynvml  # GPU监控库

# 全局配置
MAX_CONCURRENT_TASKS = 50  # 理论最大46，设置40留有余量
GPU_MEMORY_THRESHOLD = 1024  # 1G显存单位

task_queue = asyncio.Queue()
task_status = {}  # 跟踪任务状态: {task_id: "running"/"done"/"failed"}

MAX_CONCURRENT_TASKS_EX = 5
GPU_MEMORY_THRESHOLD_EX = 2048  # 2G显存单位
task_queue_ex = asyncio.Queue()
task_status_ex = {}  # 跟踪任务状态: {task_id: "running"/"done"/"failed"}




# 初始化GPU监控
def init_gpu_monitor():
    try:
        pynvml.nvmlInit()
        return True
    except:
        return False


# 获取可用显存
def get_available_gpu_memory():
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return info.free // (1024 ** 2)  # 转换为MB
    except:
        return 0


# 任务执行器
async def task_worker():
    while True:
        # 动态计算可用任务槽位
        if init_gpu_monitor():
            free_mem = get_available_gpu_memory()
            available_slots = min(MAX_CONCURRENT_TASKS, free_mem // GPU_MEMORY_THRESHOLD)
        else:
            available_slots = MAX_CONCURRENT_TASKS

        # 控制并发数量
        if task_status and (sum(1 for s in task_status.values() if s == "running") >= available_slots):
            await asyncio.sleep(2)  # 等待空闲槽位
            continue

        task_data = await task_queue.get()
        task_id, pipeline, start_time, end_time = task_data

        # 使用线程池执行GPU密集型任务
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor() as pool:
            try:
                task_status[task_id] = "running"
                # 在独立线程中运行训练
                await loop.run_in_executor(
                    pool,
                    pipeline.train,  # 需将训练方法改为同步版本
                    start_time,
                    end_time
                )
                task_status[task_id] = "done"
            except Exception as e:
                logger.error(f"Task {task_id} failed: {str(e)}")
                task_status[task_id] = "failed"
            finally:
                task_queue.task_done()

# 启动任务消费者（在应用启动时）
@router.on_event("startup")
async def startup_event():
    asyncio.create_task(task_worker())
    # 根据GPU数量启动多个worker
    for _ in range(MAX_CONCURRENT_TASKS):
        asyncio.create_task(task_worker())




# 新增任务状态查询接口
@router.get("/api/v1/task/status/{task_id}")
async def get_task_status(task_id: str):
    status = task_status.get(task_id, "not_found")
    return {
        "task_id": task_id,
        "status": status,
        "in_queue": task_queue.qsize()
    }




# # 自己训练推理用的
# async def task_worker_ex():
#     while True:
#         # 动态计算可用任务槽位
#         if init_gpu_monitor():
#             free_mem = get_available_gpu_memory()
#             available_slots = min(MAX_CONCURRENT_TASKS_EX, free_mem // GPU_MEMORY_THRESHOLD_EX)
#         else:
#             available_slots = MAX_CONCURRENT_TASKS_EX
#
#         # 控制并发数量
#         if task_status_ex and (sum(1 for s in task_status_ex.values() if s == "running") >= available_slots):
#             await asyncio.sleep(2)  # 等待空闲槽位
#             continue
#
#         task_data = await task_queue_ex.get()
#         task_id, pipeline = task_data
#
#         # 使用线程池执行GPU密集型任务
#         loop = asyncio.get_running_loop()
#         with ThreadPoolExecutor() as pool:
#             try:
#                 task_status_ex[task_id] = "running"
#                 # 在独立线程中运行训练
#                 await loop.run_in_executor(
#                     pool,
#                     pipeline.execute  # 需将训练方法改为同步版本
#
#                 )
#                 task_status_ex[task_id] = "done"
#             except Exception as e:
#                 logger.error(f"Task {task_id} failed: {str(e)}")
#                 task_status_ex[task_id] = "failed"
#             finally:
#                 task_queue_ex.task_done()


import asyncio
import torch.multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

# 自己训练推理用的，加入了进程安全管理,每次只能跑一个进程
# async def task_worker_ex():
#     while True:
#         # 动态计算可用任务槽位
#         if init_gpu_monitor():
#             free_mem = get_available_gpu_memory()
#             available_slots = min(MAX_CONCURRENT_TASKS_EX, free_mem // GPU_MEMORY_THRESHOLD_EX)
#         else:
#             available_slots = MAX_CONCURRENT_TASKS_EX
#
#         # 控制并发数量
#         if task_status_ex and (sum(1 for s in task_status_ex.values() if s == "running") >= available_slots):
#             await asyncio.sleep(2)  # 等待空闲槽位
#             continue
#
#         task_data = await task_queue_ex.get()
#         task_id, pipeline = task_data
#
#
#
#         # 创建一个进程来执行任务
#         try:
#             task_status_ex[task_id] = "running"
#             # 注意：这里使用进程，而不是线程池
#             ctx = mp.get_context('spawn')
#             process = ctx.Process(target=pipeline.execute)
#             process.start()
#             process.join()  # 等待进程执行完毕
#
#             if process.exitcode == 0:
#                 task_status_ex[task_id] = "done"
#             else:
#                 raise Exception(f"Subprocess exited with code {process.exitcode}")
#
#         except Exception as e:
#             logger.error(f"Task {task_id} failed: {str(e)}")
#             task_status_ex[task_id] = "failed"
#         finally:
#             task_queue_ex.task_done()




# 设置启动方法，多进程
mp.set_start_method('spawn', force=True)


async def task_worker_ex():
    # 创建一个进程池执行器，限制最大工作进程数为你的可用槽位数
    process_executor = ProcessPoolExecutor(max_workers=MAX_CONCURRENT_TASKS_EX)
    loop = asyncio.get_event_loop()

    pending_tasks = {}

    while True:
        # 动态计算可用任务槽位
        if init_gpu_monitor():
            free_mem = get_available_gpu_memory()
            available_slots = min(MAX_CONCURRENT_TASKS_EX, free_mem // GPU_MEMORY_THRESHOLD_EX)
        else:
            available_slots = MAX_CONCURRENT_TASKS_EX

        # 检查是否有已完成的任务，更新状态
        done_tasks = [task_id for task_id, future in pending_tasks.items() if future.done()]
        for task_id in done_tasks:
            future = pending_tasks.pop(task_id)
            try:
                result = future.result()  # 获取结果，如果有异常会在这里抛出
                task_status_ex[task_id] = "done"
                logger.info(f"Task {task_id} completed successfully")
            except Exception as e:
                logger.error(f"Task {task_id} failed: {str(e)}")
                task_status_ex[task_id] = "failed"
            finally:
                task_queue_ex.task_done()

        # 控制并发数量 - 考虑正在运行的任务和 pending 的任务
        current_running = sum(1 for s in task_status_ex.values() if s == "running")
        if current_running + len(pending_tasks) >= available_slots:
            await asyncio.sleep(2)  # 等待空闲槽位
            continue

        # 获取新任务
        try:
            task_data = await asyncio.wait_for(task_queue_ex.get(), timeout=0.1)
            task_id, pipeline = task_data

            # 提交任务到进程池
            future = loop.run_in_executor(
                process_executor,
                pipeline.execute
            )

            # 记录任务状态和future
            task_status_ex[task_id] = "running"
            pending_tasks[task_id] = future
            logger.info(f"Task {task_id} started in process pool")

        except asyncio.TimeoutError:
            # 没有新任务，继续循环
            pass
        except Exception as e:
            logger.error(f"Error getting task: {str(e)}")

    # 当工作循环结束时，清理进程池
    process_executor.shutdown(wait=True)

#启动任务消费者（在应用启动时）
@router.on_event("startup")
async def startup_event_ex():

    # 自己训练的
    asyncio.create_task(task_worker_ex())
    # 根据GPU数量启动多个worker
    for _ in range(MAX_CONCURRENT_TASKS_EX):
        asyncio.create_task(task_worker_ex())


# 新增任务状态查询接口
@router.get("/api/v1/task/status_ex/{task_id}")
async def get_task_status_ex(task_id: str):
    status = task_status_ex.get(task_id, "not_found")
    return {
        "task_id": task_id,
        "status": status,
        "in_queue": task_status_ex.qsize()
    }

# 使用异步任务
# @router.post("/api/v1/gasPredict/inferData")
# async def execute(request: TPRequest):
#
#
#     # 初始化预测管道
#     from core.pipeline.predict_pipeline import PredictPipeline
#     pipeline = PredictPipeline(
#         task_id=None,
#         area_code=request.area_code,
#         algorithms=request.algorithms
#     )
#     asyncio.create_task(pipeline.execute_async())
#     return {"code":200,"result": "success"}


# @router.post("/api/v1/gasPredict/inferData")
# async def execute(request: TPRequest):
#
#     # 初始化预测管道
#     from core.pipeline.predict_pipeline import PredictPipeline
#     pipeline = PredictPipeline(
#         task_id=None,
#         area_code=request.area_code,
#         algorithms=request.algorithms
#     )
#     task_id = request.area_code
#     await task_queue_ex.put((task_id, pipeline))
#     task_status[task_id] = "queued"
#
#     return {
#         "code": "200",
#         "message": "success",
#         "task_id": task_id,
#         "queue_position": task_queue.qsize(),
#         "status_url": f"/api/v1/task/status_ex/{task_id}"
#     }


@router.post("/api/v1/gasPredict/inferData")
async def execute(request: TPRequest):

    # 初始化预测管道
    from core.pipeline.predict_pipeline import PredictPipeline

    area_code = request.area_code
    algorithms = request.algorithms
    pipeline = PredictPipeline(
        task_id=None,
        area_code=area_code,
        algorithms=algorithms
    )
    logger.info(f'area_code is {area_code}')
    logger.info(f'algorithms is {algorithms}')
    task_id = area_code
    await task_queue_ex.put((task_id, pipeline))
    task_status[task_id] = "queued"

    return {
        "code": "200",
        "message": "success",
        "task_id": task_id,
        "queue_position": task_queue.qsize(),
        "status_url": f"/api/v1/task/status_ex/{task_id}"
    }

# def safe_gpu_execution(func,GPU_EXECUTOR):
#     """安全执行GPU任务的包装器"""
#     # 创建新的CUDA流
#     stream = torch.cuda.Stream()
#
#     def _wrapper():
#         # 设置当前设备上下文
#         with torch.cuda.device(0):  # 指定GPU设备
#             with torch.cuda.stream(stream):
#                 try:
#                     # 执行实际任务
#                     func()
#                 finally:
#                     # 确保同步
#                     torch.cuda.synchronize()
#
#     # 提交到专用线程池
#     future = GPU_EXECUTOR.submit(_wrapper)
#     return future


# 后台任务
# @router.post("/api/v1/gasPredict/train")
# async def model_train(request: TrainRequest,background_tasks: BackgroundTasks):
#
#
#     task_id = request.task_id
#     area_code = request.area_code
#     start_time = request.start_time
#     end_time = request.end_time
#     algorithms = request.algorithms
#
#     logger.info(f'\ntask_id is {task_id}\narea code is : {area_code}\nalgorithms is :{algorithms}')
#
#     algorithm_list = []
#     for algorithm in algorithms:
#         algo_name = algorithm['algorithm_name']
#         algo_info = algorithm['algorithm_info']
#         # 将数据写入yaml文件
#         yaml_path = os.path.join(PROJECT_DIR,f'configs/algorithms/{task_id}_{algo_name}.yaml')
#         with open(yaml_path, 'w') as file:
#             yaml.dump(algo_info, file, default_flow_style=False)
#         algorithm_list.append(algo_name)
#         logger.info(f"{algo_name}.yaml文件已保存。")
#
#     # 获取当前事件循环
#     loop = asyncio.get_event_loop()
#
#     from core.pipeline.predict_pipeline import PredictPipeline
#     pipeline = PredictPipeline(
#         task_id=task_id,
#         area_code=request.area_code,
#         algorithms=algorithm_list
#     )
#
#     background_tasks.add_task(
#         loop.run_in_executor,
#         ThreadPoolExecutor(),  # 使用专用线程池
#         pipeline.train,start_time,end_time)
#
#     return {"code":"200","result": "success"}


# 异步任务(生产版)
# @router.post("/api/v1/gasPredict/train")
# async def model_train(request: TrainRequest):
#     secret = request.secret
#     task_id = request.task_id
#     area_code = request.area_code
#     start_time = request.start_time
#     end_time = request.end_time
#     algorithms = request.algorithms
#
#     logger.info(f'secret is {secret}')
#     logger.info(f'\ntask_id is {task_id}\narea code is : {area_code}\nalgorithms is :{algorithms}')
#
#     if SECRET_KEY != secret:
#         return {"code":"500","message": "Invalid secret key"}
#         # raise HTTPException(
#         #     status_code=status.HTTP_401_UNAUTHORIZED,
#         #     detail="Invalid secret key"
#         # )
#     # 将字符串转换为日期格式
#     try:
#         date1 = datetime.strptime(start_time, '%Y%m%d')
#         date2 = datetime.strptime(end_time, '%Y%m%d')
#     except Exception as e:
#
#         logger.error(f'date error {e}')
#         return {"code":"500","message": "date format error"}
#
#     # 计算两个日期之间的差异
#     difference = date2 - date1
#
#     # 输出时间间隔
#     days = difference.days
#
#     if date1 > datetime.now():
#         # raise HTTPException(
#         #     status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE,
#         #     detail="The start time cannot be greater than the current time"
#         # )
#         return {"code": "500", "message": "The start time cannot be greater than the current time"}
#
#     if days < 200:
#         # raise HTTPException(
#         #     status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE,
#         #     detail="The start and end time interval is too short,smaller than 200,not enough data"
#         # )
#         return {"code": "500", "message": "The start and end time interval is too short,smaller than 200,not enough data"}
#
#     algorithm_list = []
#     try:
#         for algorithm in algorithms:
#             algo_name = algorithm['algorithm_name']
#             algo_info = algorithm['algorithm_info']
#             # 将数据写入yaml文件
#             yaml_path = os.path.join(PROJECT_DIR,f'configs/algorithms/{task_id}_{algo_name}.yaml')
#             with open(yaml_path, 'w') as file:
#                 yaml.dump(algo_info, file, default_flow_style=False)
#             algorithm_list.append(algo_name)
#             logger.info(f"{algo_name}.yaml文件已保存。")
#     except Exception as e:
#         logger.error(f'error is {e}')
#         return {"code": "500", "message": "Algorithm param error"}
#     from core.pipeline.predict_pipeline import PredictPipeline
#
#     # 得到映射code
#     new_code = get_map_code(area_code=area_code)
#     new_code = str(new_code)
#     try:
#         logger.info(f'new_code is {new_code}')
#         pipeline = PredictPipeline(
#             task_id=task_id,
#             area_code=new_code,
#             algorithms=algorithm_list
#         )
#         asyncio.create_task(pipeline.train_async(start_time=start_time, end_time=end_time))
#     except Exception as e:
#         logger.error(f'init param error is : {e}')
#         return {"code": "500", "message": "Init param error"}
#
#     return {"code":"200","message": "success"}



# 异步任务(测试版)
@router.post("/api/v1/gasPredict/train")
async def model_train(request: TrainRequest):
    secret = request.secret
    task_id = request.task_id
    area_code = request.area_code
    start_time = request.start_time
    end_time = request.end_time
    algorithms = request.algorithms

    logger.info(f'method is train')
    logger.info(f'secret is {secret}')
    logger.info(f'\ntask_id is {task_id}\narea code is : {area_code}\nalgorithms is :{algorithms}')

    if SECRET_KEY != secret:
        return {"code": "500", "message": "Invalid secret key"}
        # raise HTTPException(
        #     status_code=status.HTTP_401_UNAUTHORIZED,
        #     detail="Invalid secret key"
        # )
    # 将字符串转换为日期格式
    try:
        date1 = datetime.strptime(start_time, '%Y%m%d')
        date2 = datetime.strptime(end_time, '%Y%m%d')
    except Exception as e:

        logger.error(f'date error {e}')
        return {"code": "500", "message": "date format error"}

    # 计算两个日期之间的差异
    difference = date2 - date1

    # 输出时间间隔
    days = difference.days

    if date1 > datetime.now():
        return {"code": "500", "message": "The start time cannot be greater than the current time"}

    if days < 200:
        return {"code": "500",
                "message": "The start and end time interval is too short,smaller than 200,not enough data"}

    algorithm_list = []
    try:
        for algorithm in algorithms:
            algo_name = algorithm['algorithm_name']
            algo_info = algorithm['algorithm_info']
            # 将数据写入yaml文件
            yaml_path = os.path.join(PROJECT_DIR, f'configs/algorithms/{task_id}_{algo_name}.yaml')
            with open(yaml_path, 'w') as file:
                yaml.dump(algo_info, file, default_flow_style=False)
            algorithm_list.append(algo_name)
            logger.info(f"{algo_name}.yaml文件已保存。")
    except Exception as e:
        logger.error(f'error is {e}')
        return {"code": "500", "message": "Algorithm param error"}
    from core.pipeline.predict_pipeline import PredictPipeline

    # 得到映射code,此处是为了映射无表区域与区域信息相近的有表区域

    try:
        new_code = get_map_code(area_code=area_code)
    except Exception as e:
        logger.error(f'can not get map area')
        new_code = area_code

    new_code = str(new_code)

    try:
        logger.info(f'new_code is {new_code}')
        pipeline = PredictPipeline(
            task_id=task_id,
            area_code=new_code,
            algorithms=algorithm_list,
            ori_area_code=area_code
        )
        # asyncio.create_task(pipeline.train_async(start_time=start_time, end_time=end_time))
        # 将任务加入队列
        await task_queue.put((task_id, pipeline, start_time, end_time))
        task_status[task_id] = "queued"
    except Exception as e:
        logger.error(f'train error is : {traceback.format_exc()}')
        return {"code": "500", "message": "Init param error"}

    # return {"code":"200","message": "success"}
    return {
        "code": "200",
        "message": "success",
        "task_id": task_id,
        "queue_position": task_queue.qsize(),
        "status_url": f"/api/v1/task/status/{task_id}"
    }


@router.post("/api/v1/gasPredict/predict")
async def model_predict(request: PredictRequest):

    secret = request.secret

    task_id = request.task_id
    area_code = request.area_code
    start_time = request.start_time
    end_time = request.end_time
    algorithms = request.algorithms
    logger.info(f'method is predict')
    logger.info(f'secret is {secret}')
    logger.info(f'\ntask_id is {task_id}\narea code is : {area_code}\nalgorithms is :{algorithms}')

    if SECRET_KEY != secret:
        # raise HTTPException(
        #     status_code=status.HTTP_401_UNAUTHORIZED,
        #     detail="Invalid secret key"
        # )

        return {"code": "500", "message": "Invalid secret key"}




    # 将字符串转换为日期格式
    date1 = datetime.strptime(start_time, '%Y%m%d')
    date2 = datetime.strptime(end_time, '%Y%m%d')

    # 计算两个日期之间的差异
    difference = date2 - date1

    # 输出时间间隔
    days = difference.days

    # if date1 < datetime.now():
    #     # raise HTTPException(
    #     #     status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE,
    #     #     detail="The start time cannot be smaller than the current time"
    #     # )
    #     return {"code": "500", "message": "The start time cannot be smaller than the current time"}

    if days > 30:
        # raise HTTPException(
        #     status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE,
        #     detail="The start and end time interval cannot be greater than 30"
        # )

        return {"code": "500", "message": "The start and end time interval cannot be greater than 30"}

    algorithm_list = []
    for algorithm in algorithms:
        algo_name = algorithm['algorithm_name']
        algorithm_list.append(algo_name)

    # 得到映射code,此处是为了映射无表区域与区域信息相近的有表区域

    try:
        new_code = get_map_code(area_code=area_code)
    except Exception as e:
        logger.error(f'can not get map area')
        new_code = area_code

    new_code = str(new_code)

    from core.pipeline.predict_pipeline import PredictPipeline


    try:

        pipeline = PredictPipeline(
            task_id=task_id,
            area_code=new_code,
            algorithms=algorithm_list,
            ori_area_code=area_code
        )
        pre_result = pipeline.predict(start_time=start_time,end_time=end_time)
        res = {"task_id": task_id, "data": pre_result}
        return {"code": "200", "message": "success", "returnData": res}
    except Exception as e:
        logger.error(f'Infer error is : {traceback.format_exc()}')
        return {"code": "500", "message": "Infer error"}


@router.get("/api/v1/gasPredict/createMapCode")
def create_mcode(background_tasks: BackgroundTasks):
    background_tasks.add_task(create_map_code)
    return {"code": 200, "message": "success"}


@router.get("/api/v1/gasPredict/createTSMapCode")
def create_ts_mcode(background_tasks: BackgroundTasks,request:TSMCodeRequest):
    start_time = request.start_time
    end_time = request.end_time
    # create_ts_simi_code(start_date=start_time,end_date=end_time)
    background_tasks.add_task(create_ts_simi_code,start_time,end_time)
    return {"code": 200, "message": "success"}


@router.post("/api/v1/gasPredict/getMeterNum")
def get_meter_num(request:GetMeterNum):
    area_code = request.area_code
    num = get_meter(area_code=area_code)
    return {"code": 200, "message": "success","rerurnData": {"meterNum":num}}


@router.post("/api/v1/gasPredict/getBestParam")
def get_bparam(request:GetBestParam):
    area_code = request.area_code
    result = get_best_param(area_code=area_code)
    if isinstance(result,dict):
        return {"code": 200, "message": "success","rerurnData": [result]}
    else:
        return {"code": 500, "message": result, "rerurnData": []}


if __name__ == '__main__':

    # import yaml
    # save_path = os.path.join(PROJECT_DIR,'data/openapi.yaml')
    # with open(save_path, "w") as f:
    #     yaml.dump(router.openapi(), f, indent=2)

    # 配置CORS中间件
    # 生产环境配置

    uvicorn.run(router, host="0.0.0.0", port=6001)