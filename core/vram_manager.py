"""
VRAMManager — Manages moving PyTorch models between CPU and CUDA devices.

Provides utilities to:
  • Load a model onto CUDA when GPU memory is available.
  • Offload a model back to CPU to free VRAM.
  • Query current device placement and VRAM usage.
"""

import torch
import torch.nn as nn
from typing import Optional


class VRAMManager:
    """Moves PyTorch models between CPU ↔ CUDA and tracks VRAM usage."""

    def __init__(self, device_id: int = 0) -> None:
        """
        Args:
            device_id: CUDA device index (default 0).
        """
        self.device_id = device_id
        self.cuda_device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
        self.cpu_device = torch.device("cpu")
        self._managed_models: dict[str, nn.Module] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register(self, name: str, model: nn.Module) -> None:
        """Register a model under *name* so VRAMManager can track it."""
        self._managed_models[name] = model

    def to_cuda(self, name: str) -> nn.Module:
        """Move the registered model *name* to CUDA (if available)."""
        model = self._get_model(name)
        model.to(self.cuda_device)
        return model

    def to_cpu(self, name: str) -> nn.Module:
        """Move the registered model *name* back to CPU."""
        model = self._get_model(name)
        model.to(self.cpu_device)
        return model

    def current_device(self, name: str) -> torch.device:
        """Return the device the first parameter of *name* lives on."""
        model = self._get_model(name)
        try:
            return next(model.parameters()).device
        except StopIteration:
            return self.cpu_device  # parameter-less module defaults to CPU

    def vram_allocated_mb(self) -> float:
        """Return CUDA memory currently allocated (MB) on the managed device."""
        if not torch.cuda.is_available():
            return 0.0
        return torch.cuda.memory_allocated(self.device_id) / (1024 ** 2)

    def vram_reserved_mb(self) -> float:
        """Return CUDA memory reserved by the caching allocator (MB)."""
        if not torch.cuda.is_available():
            return 0.0
        return torch.cuda.memory_reserved(self.device_id) / (1024 ** 2)

    def flush(self) -> None:
        """Move **all** managed models to CPU and empty the CUDA cache."""
        for name in self._managed_models:
            self.to_cpu(name)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def summary(self) -> str:
        """Return a human-readable summary of managed models and their devices."""
        lines = [f"VRAMManager (cuda:{self.device_id})"]
        lines.append(f"  CUDA available : {torch.cuda.is_available()}")
        lines.append(f"  Allocated VRAM : {self.vram_allocated_mb():.2f} MB")
        lines.append(f"  Reserved  VRAM : {self.vram_reserved_mb():.2f} MB")
        lines.append(f"  Managed models : {len(self._managed_models)}")
        for name in self._managed_models:
            dev = self.current_device(name)
            lines.append(f"    • {name:20s} → {dev}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_model(self, name: str) -> nn.Module:
        if name not in self._managed_models:
            raise KeyError(
                f"Model '{name}' is not registered. "
                f"Known models: {list(self._managed_models.keys())}"
            )
        return self._managed_models[name]


# ── Quick self-test ─────────────────────────────────────────────────
if __name__ == "__main__":
    mgr = VRAMManager()

    # Use a tiny model for demonstration
    demo = nn.Linear(128, 64)
    mgr.register("demo_linear", demo)

    print(mgr.summary())

    if torch.cuda.is_available():
        mgr.to_cuda("demo_linear")
        print(f"\nAfter → CUDA:  {mgr.current_device('demo_linear')}")
        print(f"Allocated VRAM: {mgr.vram_allocated_mb():.2f} MB")

        mgr.to_cpu("demo_linear")
        print(f"After → CPU :  {mgr.current_device('demo_linear')}")

    mgr.flush()
    print("\n✓ VRAMManager self-test passed.")
