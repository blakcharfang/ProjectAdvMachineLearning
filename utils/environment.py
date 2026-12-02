from typing import Tuple
import gym
import gym_chess

_ENV = gym.make("ChessAlphaZero-v0")
_OBSERVATION_SPACE_SHAPE = _ENV.observation_space.action_space
_ACTION_SPACE = _ENV.action_space
_ENV.close()

def get_env_observation_space_shape() -> Tuple[int, int, int]:
    """
    Gets the shape of the chess observation space, used as input for a model.
    The shape is (8, 8, 119): 
        - (8, 8) for the 64 squares of the board
        - 119 for:
            - P1 pieces:        6 (king, queen, rook, bishop, knight, pawn) -> binary encoding
            - P2 pieces:        6 (same logic)
            - Repetitions:      2
            - Color:            1
            - Total move count: 1
            - P1 castling:      2 (each side)
            - P2 castling:      2
            - No-progress count:1 (50 moves draw rule)

    This encoding is from the AlphaZero paper: https://arxiv.org/pdf/1712.01815v1

    Returns
    -------
    shape: Tuple[int, int, int] = (8, 8, 119)
        The shape of the chess observation space
    """
    return _OBSERVATION_SPACE_SHAPE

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
    return _ACTION_SPACE
