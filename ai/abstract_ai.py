from abc import ABC, abstractmethod
import chess.variant

class AbstractAI(ABC):
    @abstractmethod
    def get_move(self, board: chess.variant.AtomicBoard):
        return NotImplemented
