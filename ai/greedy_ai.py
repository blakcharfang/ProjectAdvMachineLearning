"""
This file's purpose it to test the widget, it WILL be removed
"""
from models.abstract_model import AbstractModel
import chess
import random

VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}

def material(board, color):
    return sum(VAL.get(p.piece_type, 0) for p in board.piece_map().values() if p.color == color)

def greedy_ai(board):
    me = board.turn
    best, best_score = None, float("-inf")
    for m in board.legal_moves:
        board.push(m)
        if board.is_variant_loss(): # the opponent's king exploded
            score = 1e6
        else:
            score = material(board, me) - material(board, not me) + random.random() * 0.01
        board.pop()
        if score > best_score:
            best, best_score = m, score
    return best

class GreedyAI(AbstractModel):
    def get_move(self, board: AtomicBoard):
        return greedy_ai(board)
