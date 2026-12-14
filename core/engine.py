import os
# Forces Hugging Face to download everything to your E: drive
os.environ["HF_HOME"] = "E:/AI_Models_Cache" 

import torch
import gc
import subprocess
import time
import shutil
import json
import requests
from datetime import datetime
from io import BytesIO
import base64
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer
from diffusers import DiffusionPipeline
from gradio_client import Client, handle_file

# Import your specific VRAM Manager
from vram_manager import VRAMManager

# Resolve project root once — all paths are relative to this
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class PolyForgeEngine:
    def __init__(self):
        self.vram = VRAMManager(device_id=0)
        
        # --- HYBRID CLOUD SETTINGS ---
        self.tripo_api_key = os.getenv("TRIPO_API_KEY", "")  # set TRIPO_API_KEY in .env
        self.quota_file = os.path.join(PROJECT_ROOT, "outputs", "quota_tracker.json")
        self.daily_limit = 1
        
        # Model Paths
        self.qwen_dir = os.path.join(PROJECT_ROOT, "outputs", "prompt_enhancer_merged")
        self.t2i_model_id = "Tencent-Hunyuan/HunyuanDiT-v1.2-Diffusers"
        self.h3d_dir = os.path.join(PROJECT_ROOT, "Hunyuan3D-2GP")

        # Load Qwen into CPU memory on initialization
        print("[Init] Loading Qwen to CPU RAM...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.qwen_dir)
        qwen_model = AutoModelForCausalLM.from_pretrained(
            self.qwen_dir, 
            torch_dtype=torch.bfloat16,
            device_map="cpu" 
        )
        self.vram.register("qwen_enhancer", qwen_model)

    def _check_premium_quota(self):
        """Checks if the user has premium generations left today."""
        today = datetime.now().strftime("%Y-%m-%d")
        
        if os.path.exists(self.quota_file):
            with open(self.quota_file, "r") as f:
                data = json.load(f)
        else:
            data = {"date": today, "count": 0}

        # Reset if it's a new day
        if data["date"] != today:
            data = {"date": today, "count": 0}

        if data["count"] >= self.daily_limit:
            return False
            
        # If approved, log the usage and save
        data["count"] += 1
        with open(self.quota_file, "w") as f:
            json.dump(data, f)
            
        return True

    def _call_tripo3d_api(self, image_path, output_path):
        """Uploads the image to Tripo3D, polls for completion, and downloads the mesh."""
        headers = {"Authorization": f"Bearer {self.tripo_api_key}"}
        
        # 1. Upload the image to get a file token
        with open(image_path, "rb") as f:
            files = {"file": (os.path.basename(image_path), f, "image/png")}
            upload_res = requests.post("https://api.tripo3d.ai/v2/openapi/upload", headers=headers, files=files).json()
            if upload_res["code"] != 0:
                raise Exception(f"Tripo Upload Failed: {upload_res}")
            image_token = upload_res["data"]["image_token"]

        # 2. Submit the Task
        task_payload = {
            "type": "image_to_model",
            "file": {"type": "png", "file_token": image_token}
        }
        task_res = requests.post("https://api.tripo3d.ai/v2/openapi/task", headers=headers, json=task_payload).json()
        if task_res["code"] != 0:
            raise Exception(f"Tripo Task Failed: {task_res}")
        task_id = task_res["data"]["task_id"]

        # 3. Poll for Completion
        while True:
            status_res = requests.get(f"https://api.tripo3d.ai/v2/openapi/task/{task_id}", headers=headers).json()
            status = status_res["data"]["status"]
            
            if status == "success":
                model_url = status_res["data"]["result"]["model"]["url"]
                break
            elif status in ["failed", "cancelled", "unknown"]:
                raise Exception(f"Tripo Generation Failed. Status: {status}")
            
            time.sleep(5) # Wait 5 seconds before checking again

        # 4. Download the Model
        mesh_data = requests.get(model_url).content
        with open(output_path, "wb") as f:
            f.write(mesh_data)
            
        return output_path

    def _pil_to_base64(self, image: Image.Image) -> str:
        buffered = BytesIO()
        image.save(buffered, format="JPEG")
        return base64.b64encode(buffered.getvalue()).decode("utf-8")

    def _wait_for_server(self, url, timeout=900, process=None):
        for i in range(timeout):
            if process is not None and process.poll() is not None:
                raise RuntimeError(f"Server crashed (exit code {process.returncode}).")
            try:
                client = Client(url)
                print(f"[Stage 3] Server ready after {i+1}s")
                return client
            except Exception:
                if i % 30 == 0:
                    print(f"[Stage 3] Waiting for server... ({i}s elapsed)")
                time.sleep(1)
        raise TimeoutError("Server did not start.")

    # Notice the new 'use_premium' argument!
    def generate_asset_stream(self, basic_idea: str, use_premium: bool = False):
        output_dir = os.path.join(PROJECT_ROOT, "outputs")
        os.makedirs(output_dir, exist_ok=True)
        mesh_generated = False
        mesh_output = None

        # ==========================================
        # STAGE 1: Qwen Prompt Enhancement
        # ==========================================
        yield {"stage": 1, "status": "Loading Qwen to GPU...", "data": None}
        qwen_model = self.vram.to_cuda("qwen_enhancer")

        yield {"stage": 1, "status": "Enhancing prompt...", "data": None}
        prompt = (
            f"<|im_start|>user\n"
            f"Enhance this prompt for an isolated 3D asset generator. Focus ONLY on the object's materials, textures, and geometry. Do not include backgrounds, environments, or scenery: {basic_idea}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda:0")
        outputs = qwen_model.generate(**inputs, max_new_tokens=150, temperature=0.3)
        enhanced_prompt = self.tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        
        yield {"stage": 1, "status": "Prompt enhanced!", "data": {"prompt": enhanced_prompt}}

        self.vram.flush()
        del qwen_model, inputs, outputs
        gc.collect()
        torch.cuda.empty_cache()

        # ==========================================
        # STAGE 2: Hunyuan DiT (Text-to-Image)
        # ==========================================
        yield {"stage": 2, "status": "Loading Vision Model to System RAM...", "data": None}
        t2i_pipe = DiffusionPipeline.from_pretrained(
            self.t2i_model_id, 
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True  
        )
        t2i_pipe.enable_model_cpu_offload()

        yield {"stage": 2, "status": "Generating reference image...", "data": None}

        def step_callback(pipe, step_index, timestep, callback_kwargs):
            if step_index % 5 == 0:
                print(f"--> Image refining at step {step_index}...")
            return callback_kwargs

        image_result = t2i_pipe(
            enhanced_prompt, 
            num_inference_steps=25,
            callback_on_step_end=step_callback
        ).images[0]

        b64_img = self._pil_to_base64(image_result)
        yield {"stage": 2, "status": "Reference image complete!", "data": {"image_base64": b64_img}}

        temp_img_path = os.path.join(output_dir, f"temp_ref_{int(time.time())}.png")
        image_result.save(temp_img_path)

        self.vram.flush()
        del t2i_pipe
        gc.collect()
        torch.cuda.empty_cache()

        # ==========================================
        # STAGE 3: THE FORK IN THE ROAD (Cloud vs Local)
        # ==========================================
        if use_premium:
            yield {"stage": 3, "status": "Checking Premium API Quota...", "data": None}
            if self._check_premium_quota():
                yield {"stage": 3, "status": "Quota Approved! Sending to Tripo3D API (A100 Cluster)...", "data": None}
                try:
                    premium_mesh_path = os.path.abspath(os.path.join(output_dir, f"premium_hero_{int(time.time())}.glb"))
                    self._call_tripo3d_api(temp_img_path, premium_mesh_path)
                    
                    mesh_output = premium_mesh_path
                    mesh_generated = True
                    yield {"stage": 3, "status": "Premium Generation Complete!", "data": {"mesh_path": mesh_output}}
                except Exception as e:
                    yield {"stage": 3, "status": f"Tripo3D API Error: {e}. Falling back to local GPU...", "data": None}
                    use_premium = False # Fallback triggered
            else:
                yield {"stage": 3, "status": "Daily Premium Quota Exhausted! Falling back to Local GPU...", "data": None}
                use_premium = False # Fallback triggered

        # IF NOT PREMIUM, OR IF FALLBACK TRIGGERED, RUN LOCAL
        if not use_premium:
            yield {"stage": 3, "status": "Booting Hunyuan3D 2.0 Engine (Allocating 6GB Profile)...", "data": None}
            server_process = subprocess.Popen(["python", "gradio_app.py", "--profile", "4"], cwd=self.h3d_dir)

            try:
                yield {"stage": 3, "status": "Waiting for Hunyuan3D server to initialize...", "data": None}
                client = self._wait_for_server("http://127.0.0.1:8080", timeout=900, process=server_process)
                
                yield {"stage": 3, "status": "Extruding 3D Mesh & Baking PBR Textures locally...", "data": None}
                result = client.predict(
                    image=handle_file(temp_img_path),
                    check_box_rembg=True,
                    api_name="/generation_all"
                )

                final_glb_path = None
                if isinstance(result, (list, tuple)):
                    for item in reversed(result):
                        if isinstance(item, dict) and "path" in item:
                            final_glb_path = item["path"]
                            break
                        elif isinstance(item, str) and item.endswith(".glb"):
                            final_glb_path = item
                            break
                elif isinstance(result, dict) and "path" in result:
                    final_glb_path = result["path"]
                elif isinstance(result, str):
                    final_glb_path = result

                if not final_glb_path:
                    raise Exception(f"Could not parse Gradio output: {result}")

                mesh_output = os.path.abspath(os.path.join(output_dir, f"local_mesh_{int(time.time())}.glb"))
                shutil.copy(final_glb_path, mesh_output)
                mesh_generated = True

                yield {"stage": 3, "status": "Local 3D Generation Complete!", "data": {"mesh_path": mesh_output}}

            except Exception as e:
                yield {"stage": 3, "status": f"Local 3D Engine Error: {e}", "data": None}
            finally:
                server_process.terminate()
                server_process.wait()

        # ==========================================
        # STAGE 4: Finalization & Cleanup
        # ==========================================
        yield {"stage": 4, "status": "Cleaning up temporary rendering files...", "data": None}
        
        if os.path.exists(temp_img_path):
            os.remove(temp_img_path)
        
        if mesh_generated:
            yield {"stage": 4, "status": "Pipeline finished! Asset ready for Unreal Engine.", "data": {"final_mesh": mesh_output}}
        else:
            yield {"stage": 4, "status": "Pipeline finished with errors. No mesh was generated.", "data": None}