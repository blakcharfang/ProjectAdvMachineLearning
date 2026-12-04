from abc import ABC, abstractmethod
import gym
import gym_chess
import torch
import torch.nn as nn
import chess, chess.variant
import numpy as np

from utils.environment import decode, get_legal_mask

class AbstractModel(nn.Module, ABC):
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
        y = self(x)
        y = torch.softmax(y)
        return y
    def get_move(self, observation: np.ndarray) -> chess.Move:
        """
        Gives the move to play on a given observation using the model.

        Parameters
        ----------
        observation: np.ndarray
            The current state in np.ndarray format with shape (8, 8, 21)

        Returns 
        -------
        move: chess.Move
            The move to play
        """
        x = torch.from_numpy(observation)
        y = self.predict(x)
        mask = get_legal_mask()
        y[~mask] = float("-inf")
        best_moves_numbers = torch.argmax(y)
        rand_idx = torch.randint(len(best_moves_numbers), (1,))
        chosen_move_number = best_moves_numbers[rand_idx].item()
        return decode(chosen_move_number)
 
