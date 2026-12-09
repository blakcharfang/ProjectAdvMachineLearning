import numpy as np
import torch

from utils.environment import get_env_observation_space_shape

n_features = get_env_observation_space_shape()[2]
_SCALE = np.ones(n_features, dtype=np.float32)
_SCALE[n_features - 6] = 100 # moves counter 
_SCALE[n_features - 1] = 100 # no-progress counter
SCALE = torch.tensor(_SCALE).view(1, 1, 1, n_features)

def scale_batch(batch: torch.Tensor) -> torch.Tensor:
    return batch / SCALE.to(batch.device)
