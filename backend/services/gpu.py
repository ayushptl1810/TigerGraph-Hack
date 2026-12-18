"""GPU memory housekeeping for Apple-silicon (MPS) runs."""


def free_gpu_cache() -> None:
    """Release PyTorch's cached MPS blocks. No-op without MPS.

    Batches of varying length fragment the MPS allocator until it reports out-of-memory with
    tens of GiB cached; clearing between heavy steps (rerank, encode, benchmark queries) avoids that.
    """
    import torch

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
