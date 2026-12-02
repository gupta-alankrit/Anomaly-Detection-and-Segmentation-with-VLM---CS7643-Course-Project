"""Seeding and the saved random-generator state that lets a run continue exactly."""
import numpy as np
import torch


def seed_run(seed):
    """Seed torch and return a numpy generator for the data draws."""
    torch.manual_seed(seed)
    return np.random.default_rng(seed)


def rng_state(rng):
    return dict(numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all())


def restore_rng(rng, state):
    rng.bit_generator.state = state["numpy_rng"]
    torch.set_rng_state(state["torch_rng"].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
