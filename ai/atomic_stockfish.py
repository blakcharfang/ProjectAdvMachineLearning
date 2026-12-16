import chess
import sys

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

    @staticmethod
    def evaluate_model(elos: list[int], model: AbstractModel, nrb_plays: int = 100, log_file: str = "log_perf.txt") ->list[tuple[list[int],list[int]]]:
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
        log_file: str
            The file's path were the performances are saved

        Returns
        -------
        stats: list[tuple[list[int],list[int]]]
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
        AtomicStockFish.log(stats, elos, log_file)
        return stats

    @staticmethod
    def log(stats: list[tuple[list[int],list[int]]], elos:list[int], log_file: str="log_perf.txt")-> None:
        """
        Allows to stock the model's performance in a file.txt
        Parameters
        ----------
        stats: list[tuple[list[int],list[int]]]
            The performances
        elos: list[int]
            The elos used to test the model
        log_file: str
            The file's path

        Returns
        -------

        """
        log = []
        for i, elo in enumerate(elos):
            log.append(f"ELO: {elo}" 
                    f"      White wins: {stats[i][0][1]}      White defeat: {stats[i][0][2]}      White draws: {stats[i][0][0]}"
                    f"      Black wins: {stats[i][1][1]}      Black defeat: {stats[i][1][2]}      Black draws: {stats[i][1][0]}")
        text = "\n".join(log)+"\n"
        with open(log_file, 'a') as f:
            f.write(text)
        sys.stdout.write('\r'+text)
