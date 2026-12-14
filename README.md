# PolyForge: Hybrid Text-to-3D Asset Pipeline

Type a short idea such as "medieval sword" and get back a textured 3D model (`.glb`) ready for a game engine. It runs on a 6 GB consumer GPU, with an optional cloud path.

## Pipeline

```
"medieval sword"
   │
   ▼  Stage 1: prompt enhancer (Qwen2.5-1.5B-Instruct + LoRA, fine-tuned here)
"a medieval longsword with a worn steel blade, leather-wrapped grip, ..."
   │
   ▼  Stage 2: text-to-image (HunyuanDiT v1.2, CPU offload)
reference image
   │
   ├─▶ Stage 3a: local Hunyuan3D-2 (mini shape model + paint/delight textures) on the GPU
   └─▶ Stage 3b: Tripo3D cloud API (premium mode, daily quota; falls back to local on error)
   │
   ▼
textured .glb mesh
```

## Highlights

- **Fits in 6 GB of VRAM:** a `VRAMManager` moves each model between CPU and GPU, so only one stage sits on the GPU at a time. The cache is cleared between stages.
- **Job queue:** FastAPI takes requests and returns a task ID immediately. A Celery worker with Redis runs the GPU pipeline one job at a time and streams stage-by-stage progress back to `/status/{task_id}`.
- **Hybrid compute:** free local generation by default, or Tripo3D in the cloud when premium mode is chosen. A daily quota tracker limits cloud calls, and any cloud error falls back to the local GPU.
- **Fine-tuned prompt enhancer:** Qwen2.5-1.5B-Instruct trained with LoRA (r=8, q/v projections, TRL `SFTTrainer`, 200 steps) on 1,798 pairs of short and detailed prompts, then merged into a standalone model.
- **Docker:** CUDA 12.1 image plus a Compose file for Redis, the API and a GPU worker (NVIDIA Container Toolkit, WSL2).

## Repository layout

| Path | Contents |
| --- | --- |
| `core/engine.py` | 4-stage generation pipeline (streaming generator) |
| `core/vram_manager.py` | Moves models between CPU and GPU and tracks VRAM |
| `core/api.py`, `core/worker.py` | FastAPI queue API and Celery worker |
| `core/train.py`, `core/merge.py`, `core/inference.py` | LoRA fine-tuning, adapter merge, interactive test |
| `core/download_models.py` | Downloads only the Hunyuan3D weights the pipeline needs |
| `core/Dockerfile`, `core/docker-compose.yml` | Container setup |
| `data/` | Training data: 1,798 short/detailed prompt pairs, plus the script that builds them |

## Run it

Requirements: NVIDIA GPU with 6 GB+ VRAM, CUDA 12.x, Python 3.10, Redis.

```bash
# 1. The local 3D engine (third-party), cloned inside this folder
git clone https://github.com/deepbeepmeep/Hunyuan3D-2GP.git
#    install its requirements, then build nvdiffrast (see build_nvdiffrast.bat on Windows)

# 2. PolyForge
pip install -r core/requirements.txt peft trl datasets
python core/download_models.py       # Hunyuan3D-2mini + texture models
python data/format_hunyuan_dataset.py
python core/train.py                 # LoRA fine-tune
python core/merge.py                 # merge adapter -> outputs/prompt_enhancer_merged

# 3. Generate
python core/test.py                  # interactive, choose local (F) or premium (P)
# or as a service:
celery -A worker.celery_app worker   # from core/
uvicorn api:app --port 8000          # POST /generate/asset, GET /status/{task_id}
```

For premium mode, set `TRIPO_API_KEY` as an environment variable (see `.env.example`).

## Tech stack

Python · PyTorch · Hugging Face Transformers · PEFT/LoRA · TRL · Diffusers (HunyuanDiT) · Hunyuan3D-2 · FastAPI · Celery · Redis · Docker · CUDA
