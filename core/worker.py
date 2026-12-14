from celery import Celery
from engine import PolyForgeEngine

# Connect Celery to the local Redis (Memurai) server
# It uses Redis for both the message broker (the queue) and the backend (storing the results)
celery_app = Celery(
    "polyforge_tasks",
    broker="redis://localhost:6379/0",
    backend="redis://localhost:6379/0"
)

# Initialize the engine ONCE when the worker boots up, not every time a task runs!
engine = PolyForgeEngine()

@celery_app.task(bind=True)
def generate_3d_task(self, prompt: str, use_premium: bool):
    """The actual background job that runs on the RTX 3060 or Cloud API."""
    final_mesh = None
    
    # Run the generator just like we did in test_run.py
    for update in engine.generate_asset_stream(prompt, use_premium=use_premium):
        # MAGIC: We report our progress back to Redis so FastAPI can see it!
        self.update_state(
            state='PROCESSING',
            meta={'stage': update['stage'], 'status': update['status']}
        )
        
        # Catch the final file path when it's done
        if update["data"] and ("final_mesh" in update["data"] or "mesh_path" in update["data"]):
            final_mesh = update["data"].get("final_mesh") or update["data"].get("mesh_path")

    if final_mesh:
        return {"mesh_url": final_mesh}
    
    raise Exception("Pipeline finished but no mesh was returned.")