from typing import Tuple
import gym
import gym_chess
import torch

_ENV = gym.make("ChessAlphaZero-Markov")
_ENV.reset()

def get_env_observation_space_shape() -> Tuple[int, int, int]:
    """
    Gets the shape of the chess observation space, used as input for a model.
    The shape is (8, 8, k * 14 + 7): 
        - (8, 8) for the 64 squares of the board
        - k * 14 + 7 for:
            - k previous positions times
                - P1 pieces:        6 (king, queen, rook, bishop, knight, pawn) -> binary encoding
                - P2 pieces:        6 (same logic)
                - Repetitions:      2

            - Color:            1
            - Total move count: 1
            - P1 castling:      2 (each side)
            - P2 castling:      2
            - No-progress count:1 (50 moves draw rule)

    This encoding format is from the AlphaZero paper: https://arxiv.org/pdf/1712.01815v1
    If the environment is 'ChessAlphaZero-Markov', then k = 1

    Returns
    -------
    shape: Tuple[int, int, int] = (8, 8, k * 14 + 7)
        The shape of the chess observation space
    """
    return _ENV.observation_space.shape

def get_env_action_space() -> int:
    """
    Gets the chess action space as a number, used as output for a model
    The number is 4672 = 8*8*73:
        - 8*8 for 64 squares of the board 
        - 73 for:
            - 56 possible queen moves from the square 
                Counts for the queen, king, rooks, bishops, pawns base moves or queen promotions
            - 8 possible knight moves from the square
            - 9 possible underpromotions (to rook, bishop, knight for base movement and both captures)

    This encoding is from the AlphaZero paper: https://arxiv.org/pdf/1712.01815v1

    Returns
    -------
    action_space: int = 4672
        The chess action space as number
    """
    return _ENV.action_space

def get_legal_mask(env: gym_chess.Chess) -> torch.Tensor:
    mask = torch.zeros(get_env_action_space(), dtype=torch.bool)
    mask[env.legal_actions] = True
    return mask
