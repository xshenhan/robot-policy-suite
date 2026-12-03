"""Stand-in for Re3Sim's `torch_utils.distributed`; the backbone only calls `print0`."""
import torch.distributed


def print0(*args, **kwargs):
    if not torch.distributed.is_available() or not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        print(*args, **kwargs)
