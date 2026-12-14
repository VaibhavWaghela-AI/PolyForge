from fastapi import FastAPI
from pydantic import BaseModel
from worker import generate_3d_task
from celery.result import AsyncResult
import uvicorn

app = FastAPI(title="PolyForge Queue API")

class GenerationRequest(BaseModel):
    prompt: str
    use_premium: bool = False

@app.post("/generate/asset")
async def generate_asset(request: GenerationRequest):
    # .delay() is the magic Celery command. It throws the task into Redis immediately.
    task = generate_3d_task.delay(request.prompt, request.use_premium)
    
    # We immediately hand the Task ID back to Nova. No freezing!
    return {
        "message": "Task added to queue",
        "task_id": task.id
    }

@app.get("/status/{task_id}")
async def get_status(task_id: str):
    # Ask Redis what the status of this specific ticket is
    task_result = AsyncResult(task_id)
    
    response = {
        "task_id": task_id,
        "status": task_result.status,
    }

    # If the engine is currently streaming updates, pass them to the user
    if task_result.status == 'PROCESSING':
        response["progress"] = task_result.info 
    
    # If it's completely finished, pass the final .glb file path
    elif task_result.status == 'SUCCESS':
        response["result"] = task_result.result 
        
    elif task_result.status == 'FAILURE':
        response["error"] = str(task_result.info)
        
    return response

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)