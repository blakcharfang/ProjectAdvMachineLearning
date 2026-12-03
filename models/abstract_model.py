from abc import ABC, abstractmethod
import gym
import gym_chess
import torch
import torch.nn as nn
import chess, chess.variant

class AbstractModel(nn.Module, ABC):
    def predict(self, x: torch.Tensor) -> torch.LongTensor:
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
    def get_move(self, env: gym_chess.Chess) -> chess.Move:
        """
        Gives the move to play on a given board using the model.

        Parameters
        ----------
        board: chess.variant.AtomicBoard
            The current state in an atomic chess position format

        Returns 
        -------
        move: chess.Move
            The move to play
        """
        env.
        y = self.predict()
        pass # TODO
 
