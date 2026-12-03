"""Build the torchrun command for one node, resolving node-level settings before workers start."""
from __future__ import annotations

import os


def allocation_counts(allocation):
    """Return (nodes, GPUs per node) of a site's `training` allocation."""
    return int(allocation["nodes"]), int(allocation["gpus_per_node"])


def launcher(python, allocation, train, *, rps_training_loop=False):
    """Return the `python -m torch.distributed.run` argv for this node of `allocation`.

    The global batch size is checked first. A multi-node launch reads this node's rank from
    RPS_NODE_RANK, NODE_RANK or RANK (as Kubeflow's PyTorchJob sets it), and the rendezvous from
    RPS_MASTER_ADDR/RPS_MASTER_PORT or MASTER_ADDR/MASTER_PORT (port 29500 by default).

    Args:
        python: Interpreter to run torchrun with.
        allocation: The site's `training` section (`nodes`, `gpus_per_node`).
        train: The experiment's `train:` block.
        rps_training_loop: Check batch sizes as the RPS training loop does (`rank_batch_sizes`).

    Raises:
        ValueError: If the allocation and batch settings do not give `global_batch_size`.
    """
    nodes, devices = allocation_counts(allocation)
    if rps_training_loop:
        from robot_policy_suite.training.batches import rank_batches
        rank_batches(train, nodes * devices)
    else:
        expected = nodes * devices * train["batch_size"] * train["gradient_accumulation"]
        if expected != train["global_batch_size"]:
            raise ValueError(f"Batch mismatch: {nodes} x {devices} x {train['batch_size']} x "
                             f"{train['gradient_accumulation']} = {expected}, expected {train['global_batch_size']}; "
                             "adjust the allocation or training batch settings")
    rank = int(next((os.environ[k] for k in ("RPS_NODE_RANK", "NODE_RANK", "RANK") if k in os.environ),
                    "0" if nodes == 1 else None))
    master = next((os.environ[k] for k in ("RPS_MASTER_ADDR", "MASTER_ADDR") if os.environ.get(k)),
                  "localhost" if nodes == 1 else "").strip()
    port = next((os.environ[k] for k in ("RPS_MASTER_PORT", "MASTER_PORT") if os.environ.get(k)), "29500")
    return [python, "-B", "-u", "-m", "torch.distributed.run", f"--nnodes={nodes}",
            f"--nproc-per-node={devices}", f"--node-rank={rank}",
            f"--master-addr={master}", f"--master-port={port}"]
