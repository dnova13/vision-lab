"""PyTorch 연산 장치 선택.

NVIDIA GPU(cuda) → Apple Silicon GPU(mps) → CPU 순서로 가장 빠른 장치를 고른다.
"""

from __future__ import annotations


def pick_device(preferred: str | None = None) -> str:
    """사용할 장치 이름을 돌려준다. preferred를 주면 그 값을 그대로 쓴다."""
    if preferred:
        return preferred
    import torch  # torch는 무거우므로 필요할 때만 import

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
