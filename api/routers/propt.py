from fastapi import APIRouter,BackgroundTasks
from pathlib import Path
import sys
import os
PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
PROJECT_DIR = os.path.join(PROJECT_DIR, '')
print(f'========PROJECT_DIR  is {PROJECT_DIR}=======')
sys.path.append(PROJECT_DIR)


from core.algorithms.propt.prophet_server import ProphetModel
from api.schemas.request import ProphetRequest
import uvicorn
router = APIRouter()


@router.post("/api/v1/gasPredict/propt")
async def predict(request: ProphetRequest):

    model = ProphetModel(
        data=request.data,
        output_size = request.output_size

    )
    result = model.forward()
    return {"result": result}



if __name__ == '__main__':

    uvicorn.run(router, host="0.0.0.0", port=6002)
