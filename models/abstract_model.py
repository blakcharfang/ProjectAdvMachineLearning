from abc import ABC, abstractmethod
from typing import Any, Self
import gym
import gym_chess
import torch
import torch.nn as nn
import chess, chess.variant
import numpy as np

from utils.environment import ENV_NAME, decode, get_legal_mask

class AbstractModel(nn.Module, ABC):

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._eval_env = None
        super().__init__(*args, **kwargs)
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Gives the best moves' indexes using the model's network.

        Parameters
        ----------
        x: torch.Tensor 
            The input tensor

        Returns
        -------
        y: torch.LongTensor 
            The moves' scores predicted by the model
        """
        if len(x.shape) == 3: # out of batch observation
            x = x.unsqueeze(0)
        y = self(x)
        y = torch.softmax(y, dim=1)
        return y

    def get_action(self, current_state: np.ndarray, env) -> int:
        """
        Computes the action to do based on a given the current state using the model.

        Parameters
        ----------
        current_state: np.ndarray
            The current state in the AlphaZero encoding format
        env 
            The current state environment

        Returns 
        -------
        best_action: int
            The action to do according to the model
        """
        device = next(self.parameters()).device
        x = torch.from_numpy(current_state).to(device)
        mask = get_legal_mask(env).to(device)
        actions = self.predict(x).masked_fill(~mask, -1e9)
        best_action = torch.argmax(actions).item()
        return best_action

    def eval(self) -> Self:
        self._eval_env = gym.make(ENV_NAME)
        return super().eval()

    def get_move(self, board: chess.variant.AtomicBoard) -> chess.Move:
        """
        Computes , using get_action(), the chess move to do based on the current state using the model.

        Parameters
        ----------
        board: chess.variant.AtomicBoard
            The current position

        Returns 
        -------
        best_move: int
            The chess move to do according to the model
        """
        if self._eval_env is None:
            raise RuntimeError(f"The model {self._get_name()} is not in eval mode.")
        current_state = self._eval_env.reset(board=board)
        return decode(self.get_action(current_state, self._eval_env), self._eval_env)

 
