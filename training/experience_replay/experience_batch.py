from typing import NamedTuple

import torch

from utils.scaling import scale_batch


class ExperienceBatch(NamedTuple):
    current_states: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_states: torch.Tensor
    end_flags: torch.BoolTensor
    next_masks: torch.BoolTensor

    def to(self, device: torch.device | str) -> ExperienceBatch:
        return ExperienceBatch(
            *(tensor.to(device) for tensor in self)
        )

    def scale(self) -> ExperienceBatch:
        return self._replace(
            current_states=scale_batch(self.current_states),
            next_states=scale_batch(self.next_states)
        )
