import chess
import gym

from chess import engine, Move
from chess.variant import AtomicBoard
from pytorch_lightning.trainer.connectors.logger_connector import result

from models.abstract_model import AbstractModel
from utils.environment import ENV_NAME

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

    @staticmethod
    def evaluate_model(elos: list[int], model: AbstractModel, nrb_plays: int = 100):
        """
        Used to evaluates a model's performance against varying elo stockfish
        Parameters
        ----------
        elos: lits[int]
            The elos to test
        model: AbstractModel
            The model to test
        nrb_plays: int
            number of plays

        Returns
        -------
        stats: list
            A list that contains for each elos The number of draws, wins, defeats depending on the color of the model
            (chess.WHITE, chess.BLACK).

        """
        stats = []

        for elo in elos:
            stockfish = AtomicStockFish(elo)
            result = {chess.WHITE: [0,0,0], chess.BLACK:[0,0,0]}

            for play in range(nrb_plays):
                print("elo: "+str(elo)+", play: "+ str(play))
                board = AtomicBoard()
                color_turn = chess.WHITE if play%2 == 0 else chess.BLACK

                while not board.is_game_over():
                    current_player = model if board.turn == color_turn else stockfish
                    move = current_player.get_move(board=board)
                    board.push(move)

                out = board.result()
                if out == "1/2-1/2":
                    idx = 0
                elif (out == "1-0" and color_turn == chess.WHITE) or (out == "0-1" and color_turn == chess.BLACK):
                    idx = 1
                else:
                    idx = 2
                result[color_turn][idx] +=1

            stockfish.end()
            stats.append((result[chess.WHITE], result[chess.BLACK]))

        return stats