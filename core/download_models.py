"""
Pre-downloads ONLY the required models for Hunyuan3D-2GP pipeline.
- Shape: tencent/Hunyuan3D-2mini  (~2.5 GB, already downloading)
- Texture: only hunyuan3d-paint-v2-0 + hunyuan3d-delight-v2-0 subfolders (~5 GB)
"""
import os
os.environ["HF_HOME"] = "E:/AI_Models_Cache"

from huggingface_hub import snapshot_download

# 1) Mini shape model (0.6B) - used by default in gradio_app.py
print("=" * 60)
print("  [1/2] Hunyuan3D-2mini (Shape model, ~2.5 GB)")
print("=" * 60)
snapshot_download(
    repo_id="tencent/Hunyuan3D-2mini",
    ignore_patterns=["*.md", "*.txt"],
)
print("  ✅ Shape model done.\n")

# 2) Only the texture + delight subfolders from tencent/Hunyuan3D-2
#    We do NOT need: hunyuan3d-dit-v2-0* (the full 2.6B shape model)
print("=" * 60)
print("  [2/2] Hunyuan3D-2 Texture models only (~5 GB)")
print("        (hunyuan3d-paint-v2-0 + hunyuan3d-delight-v2-0)")
print("=" * 60)
snapshot_download(
    repo_id="tencent/Hunyuan3D-2",
    allow_patterns=[
        "hunyuan3d-paint-v2-0/**",
        "hunyuan3d-delight-v2-0/**",
    ],
    ignore_patterns=["*.md", "*.txt"],
)
print("  ✅ Texture models done.\n")

print("✅ ALL DONE. Run python core/test.py — server will start in ~1-2 minutes.")
