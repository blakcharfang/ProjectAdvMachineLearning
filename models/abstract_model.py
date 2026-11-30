from abc import ABC, abstractmethod
import chess.variant

class AbstractModel(ABC):
    @abstractmethod
    def get_move(self, board: chess.variant.AtomicBoard):
        return NotImplemented
