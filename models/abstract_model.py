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

    def get_action(self, observation: np.ndarray, env) -> int:
        """
        Computes the action to do based on a given observation using the model.

        Parameters
        ----------
        observation: np.ndarray
            The current state in the AlphaZero encoding format
        env 
            The current state environment

        Returns 
        -------
        best_action: int
            The action to do according to the model
        """
        x = torch.from_numpy(observation)
        y = self.predict(x)
        mask = get_legal_mask(env)
        y[~mask] = float("-inf")
        best_actions = torch.argmax(y)
        rand_idx = torch.randint(len(best_actions), (1,))
        best_action = best_actions[rand_idx].item()
        return best_action


    def get_move(self, observation: np.ndarray, env) -> chess.Move:
        """
        Computes , using get_action(), the chess move to do based on a given observation using the model.

        Parameters
        ----------
        observation: np.ndarray
            The current state in the AlphaZero encoding format
        env 
            The current state environment

        Returns 
        -------
        best_move: int
            The chess move to do according to the model
        """
        return decode(self.get_action(observation, env))
 
