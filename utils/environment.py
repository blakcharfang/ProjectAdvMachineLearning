from typing import List, Tuple
import chess, chess.variant
import gym
import gym_chess
import torch

ENV_NAME = "ChessAlphaZeroMarkov-v0"
_ENV = gym.make(ENV_NAME)
_ENV.reset(board=chess.variant.AtomicBoard())

def get_env_observation_space_shape() -> Tuple[int, int, int]:
    """
    Gets the shape of the chess observation space, used as input for a model.
    The shape is (8, 8, k * 14 + 7): 
        - (8, 8) for the 64 squares of the board
        - k * 14 + 7 for:
            - k previous positions, times
                - P1 pieces:        6 (king, queen, rook, bishop, knight, pawn) -> binary encoding
                - P2 pieces:        6 (same logic)
                - Repetitions:      2

            - Color:            1
            - Total move count: 1
            - P1 castling:      2 (each side)
            - P2 castling:      2
            - No-progress count:1 (50 moves draw rule)

    This encoding format is from the AlphaZero paper: https://arxiv.org/pdf/1712.01815v1
    If the environment is 'ChessAlphaZero-Markov', then k = 1 (only the current state is taken into account)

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
    return _ENV.action_space.n

def get_legal_actions(env) -> List[int]:
    """
    Gets all the legal actions in the current state (env)

    Parameters
    ----------
    env
        The current state environment

    Returns
    -------
    legal_actions: List[int]
        A list containing all the legal_actions
    """
    return env.legal_actions

def get_legal_mask(env) -> torch.Tensor:
    """
    Computes an atomic chess legal actions mask in the current state

    Parameters
    ----------
    env 
        The current state environment

    Returns
    -------
    mask: torch.Tensor (4672,)
        A boolean tensor of length 4672 (for all the possible moves) 
        indicating for each move wether or not it is legal
    """
    mask = torch.zeros(get_env_action_space(), dtype=torch.bool)
    mask[get_legal_actions(env)] = True
    return mask

def decode(move_number: int, env) -> chess.Move:
    """
    Translates a move number to its corresponding chess.Move based on the AlphaZero encoding

    Parameters
    ----------
    move_number: int 
        The move number

    Returns 
    -------
    move: chess.Move 
        The chess move corresponding to move_number
    """
    return env.decode(move_number)

