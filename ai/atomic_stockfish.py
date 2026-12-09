from chess import engine, Move
from chess.variant import AtomicBoard
from models.abstract_model import AbstractModel

Path = "resources/fairy-stockfish-largeboard_x86-64"


class AtomicStockFish(AbstractModel):
    def __init__(self, elo: int) -> None:
        """
        It initialisez a stockfish agent for atomic chess from execution file and configure it with a specific elo.

        Parameters
        ----------
        elo
        """
        self.engine = engine.SimpleEngine.popen_uci(Path)
        self.engine.configure({"UCI_LimitStrength": True, "UCI_Elo": elo})

    def get_move(self, board: AtomicBoard) -> Move|None:
        """
        Return the move chosen by the stockfish agent

        Parameters
        ----------
        board : The current board where stockfish have to choose a move.

        Returns
        -------
        an instance of chess.Move

        """
        return self.engine.play(board, engine.Limit(time=0.1)).move

    def end(self) -> None:
        """
        Function needed to finish chess.engine execution.

        Returns
        -------
        """
        self.engine.quit()