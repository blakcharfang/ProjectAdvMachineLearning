from typing import Tuple
import torch
import torch.nn as nn
import chess.variant

from models.utils.res_block import ResBlock
from models.abstract_model import AbstractModel
from utils.environment import get_env_action_space, get_env_observation_space_shape

class DQN(nn.Module, AbstractModel):
    """
    Deep Q-Network for atomic chess
    """
    def __init__(
        self,
        input_dim: Tuple[int, int, int] = get_env_observation_space_shape(),
        output_dim: int = get_env_action_space(),
        n_resblocks: int = 4,
        hidden_channels: int = 64,
    ) -> None:
        """
        Defines the architecture of the model: 
        the input is passed convolutional / residual layers then flattened to obtain the move selection.

        Parameters
        ----------
        input_dim: Tuple[int, int, int]
            The input dimension, a chessboard observation space shape (8, 8, 119) by default
        output_dim: int
            The output dimension, a chessboard action space (4672) by default
        n_resblocks: int
            The number of residual blocks
        hidden_channels: int 
            The channels used in hidden layers
        """
        super().__init__()
        self.input_dim = get_env_observation_space_shape() # (8, 8, 119)
        self.output_dim = get_env_action_space() # 4672
        in_channels = self.input_dim[2]
        head_channels = hidden_channels // 2

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
            nn.ReLU()
        )
        self.blocks = nn.Sequential(
            *[ResBlock(hidden_channels) for _ in range(n_resblocks)]
        )
        self.head = nn.Sequential(
            nn.Conv2d(hidden_channels, head_channels, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(self.input_dim[0] * self.input_dim[1] * head_channels, self.output_dim)
        )

    def forward(self, x: torch.Tensor):
        """
        Forward pass of the model.

        Parameters
        ----------
        x: torch.Tensor 
            The input tensor

        Returns
        -------
        x: torch.Tensor
            The output tensor 
        """
        x = x.permute(0, 3, 1, 2).float() # (B, H, W, C) -> (B, C, H, W) for convolutional layers
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        return x

    def predict(self, x: torch.Tensor):
        """
        Gives the best moves' indexes using the model's network.

        Parameters
        ----------
        x: torch.Tensor 
            The input tensor

        Returns
        -------
        y: torch.LongTensor 
            Indexes of the best moves
        """
        y = self(x)
        y = torch.softmax(y)
        return torch.argmax(y)

    def get_move(self, board: chess.variant.AtomicBoard):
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
        pass # TODO
        
