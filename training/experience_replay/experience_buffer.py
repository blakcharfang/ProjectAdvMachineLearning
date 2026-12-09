import numpy as np
from typing import List, Tuple

import torch
from random import choices

from training.experience_replay.experience_batch import ExperienceBatch
from utils.environment import get_env_action_space, get_env_observation_space_shape
from utils.scaling import scale_batch

class ExperienceBuffer:
    def __init__(self, capacity: int) -> None:
        """
        Initializes all the necessary arrays for the experiences

        Parameters
        ----------
        capacity: int 
            The maximum size of the experience buffer
        """
        self.capacity = capacity
        _, n_width, n_features = get_env_observation_space_shape() # (8, 8, 21)
        n_action_space = get_env_action_space() # 4672
        self.current_states = np.zeros((self.capacity, n_width, n_width, n_features), dtype=np.uint16)
        self.actions = np.zeros(self.capacity, dtype=np.uint16)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.next_states = np.zeros((self.capacity, n_width, n_width, n_features), dtype=np.uint16)
        self.end_flags = np.zeros(self.capacity, dtype=bool)
        self.next_masks = np.zeros((self.capacity, n_action_space), dtype=bool)
        self.length = 0
        self.i = 0

    def __len__(self) -> int:
        return self.length

    def add(
        self, 
        current_state: np.ndarray, 
        action: int, 
        reward: float, 
        next_state: np.ndarray, 
        end_flag: bool, 
        next_mask: np.ndarray
    ) -> None:
        """
        Adds an experience to the experience buffer 

        Parameters
        ----------
        current_state: np.ndarray
            The current state of the experience
        action: int 
            The action taken in the experience
        reward: int 
            The reward of the experience
        next_state: np.ndarray
            The state resulting the action taken in the experience
        end_flag: bool 
            Indicates wether the game is finished or not
        next_mask: np.ndarray
            Next state's legal actions mask
        """
        self.current_states[self.i] = current_state
        self.actions[self.i] = action
        self.rewards[self.i] = reward
        self.next_states[self.i] = next_state
        self.end_flags[self.i] = end_flag
        self.next_masks[self.i] = next_mask
        self.i = (self.i + 1) % self.capacity
        self.length = min(self.length + 1, self.capacity)

    def sample(
        self, 
        batch_size: int, 
        device: torch.device | str
    ) -> ExperienceBatch:
        """
        Randomly chooses 'batch_size' experiences

        Parameters
        ----------
        batch_size: int 
            The batch size 
        device: torch.device | str
            The device where the experiences are transfered to

        Returns 
        -------
        experience_batch: ExperienceBatch
            The batch containing the experiences
        """
        idxs = np.random.randint(0, self.length, size=batch_size)
        t = lambda x: torch.from_numpy(x[idxs])
        experience_batch = ExperienceBatch(
            t(self.current_states), 
            t(self.actions), 
            t(self.rewards), 
            t(self.next_states), 
            t(self.end_flags), 
            t(self.next_masks)
        ).to(device).scale()
        return experience_batch

