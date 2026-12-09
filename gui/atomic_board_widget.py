import anywidget, traitlets
import chess, chess.svg
import random
from chess.variant import AtomicBoard
from models.abstract_model import AbstractModel

class AtomicBoardWidget(anywidget.AnyWidget):
    """
    Clickable atomic chess board with a start menu (player vs player / player vs AI).

    AI contract:
    - `board` is a COPY of the position: you can push/pop on it freely.
    - It is always the AI's turn to move and the game is never over.
    - Return a chess.Move, a UCI string ("e2e4", "e7e8q") or a SAN string ("Nf3").
    - The move must be in board.legal_moves, otherwise the error is shown
      and you can retry the AI or undo.
    Stored in `self._ai`.
    """
    _esm = "gui/render.js"
    state = traitlets.Dict().tag(sync=True)
    pieces = traitlets.Dict().tag(sync=True)

    def __init__(self, ai: AbstractModel=None, **kwargs):
        super().__init__(**kwargs)
        self._ai = ai
        self.board = AtomicBoard()
        self.mode = "menu"          # "menu" | "pvp" | "ai"
        self.human = chess.WHITE    # human player's color in "ai" mode
        self.game_id = 0
        self._last, self._boom = [], []
        self._thinking = False
        self._error = ""
        self.pieces = {s: chess.svg.piece(chess.Piece.from_symbol(s)) for s in "KQRBNPkqrbnp"}
        self.on_msg(self._on_msg)
        self._sync()

    # AI
    @property
    def ai(self):
        return self._ai

    @ai.setter
    def ai(self, value):
        self._ai = value
        self._sync()

    def _ask_ai(self, board: AtomicBoard):
        response = self._ai.get_move(board)
        if isinstance(response, chess.Move):
            move = response
        elif isinstance(response, str):
            try:
                move = board.parse_san(response)
            except ValueError:
                move = board.parse_uci(response)
        else:
            raise TypeError(f"the AI must return a Move or a string, not {type(response).__name__}")
        if move not in board.legal_moves:
            raise ValueError(f"illegal move: {move.uci()}")
        return move

    def _maybe_ai(self):
        b = self.board
        if self.mode != "ai" or self._ai is None or b.is_game_over() or b.turn == self.human:
            return
        self._thinking, self._error = True, ""
        self._sync()
        try:
            self._apply(self._ask_ai(b.copy()))
        except Exception as e:
            self._error = f"{type(e).__name__}: {e}"
        finally:
            self._thinking = False
        self._sync()

    # Game logic 
    def _new_game(self):
        self.board = AtomicBoard()
        self._last, self._boom, self._error = [], [], ""
        self.game_id += 1

    def _apply(self, move):
        before = {s for s in chess.SQUARES if self.board.piece_at(s)}
        capture = self.board.is_capture(move)
        self.board.push(move)
        after = {s for s in chess.SQUARES if self.board.piece_at(s)}
        self._last = [chess.square_name(move.from_square), chess.square_name(move.to_square)]
        self._boom = ([chess.square_name(s) for s in before - after if s != move.from_square]
                      if capture else [])

    def _refresh_last(self):
        self._boom = []
        if self.board.move_stack:
            m = self.board.peek()
            self._last = [chess.square_name(m.from_square), chess.square_name(m.to_square)]
        else:
            self._last = []

    def _human_to_move(self):
        return self.mode == "pvp" or self.board.turn == self.human

    def _sync(self):
        b = self.board
        legal, promos = {}, set()
        if self.mode != "menu" and not self._thinking and not b.is_game_over() and self._human_to_move():
            for m in b.legal_moves:
                frm, to = chess.square_name(m.from_square), chess.square_name(m.to_square)
                legal.setdefault(frm, [])
                if to not in legal[frm]:
                    legal[frm].append(to)
                if m.promotion:
                    promos.add(m.uci()[:4])

        if self.mode == "menu":
            status = ""
        elif self._error:
            status = f"Warning: the AI failed ({self._error}). Undo a move or retry the AI."
        elif b.is_game_over():
            status = f"Game over: {b.result()}"
            if b.is_variant_end():
                status += " (king exploded)"
        elif self._thinking:
            status = "The AI is thinking..."
        else:
            if self.mode == "ai":
                status = "Your move" if b.turn == self.human else "AI to move"
            else:
                status = ("White" if b.turn == chess.WHITE else "Black") + " to move"
            if b.is_check():
                status += " - check!"

        self.state = {
            "mode": self.mode, "has_ai": self._ai is not None,
            "human": "white" if self.human == chess.WHITE else "black",
            "game_id": self.game_id, "thinking": self._thinking, "error": bool(self._error),
            "fen": b.fen(), "legal": legal, "promos": sorted(promos),
            "last": self._last, "boom": self._boom, "status": status,
            "over": b.is_game_over(),
            "turn": "white" if b.turn == chess.WHITE else "black",
        }

    def _on_msg(self, _, content, buffers):
        t = content.get("type")

        if t == "start":
            mode = content.get("mode")
            if mode not in ("pvp", "ai") or (mode == "ai" and self._ai is None):
                return
            color = content.get("color", "white")
            if color == "random":
                color = random.choice(["white", "black"])
            self.human = chess.BLACK if color == "black" else chess.WHITE
            self.mode = mode
            self._new_game()
            self._sync()
            self._maybe_ai()
            return

        if t == "menu":
            self.mode = "menu"
            self._sync()
            return

        if self.mode == "menu" or self._thinking:
            return

        if t == "move":
            if not self._human_to_move():
                return
            try:
                move = chess.Move.from_uci(content["uci"])
            except ValueError:
                return
            if move in self.board.legal_moves:
                self._apply(move)
                self._sync()
                self._maybe_ai()
        elif t == "undo":
            if not self.board.move_stack:
                return
            self.board.pop()
            if self.mode == "ai" and self.board.turn != self.human and self.board.move_stack:
                self.board.pop()   # also undo the AI's reply
            self._error = ""
            self._refresh_last()
            self._sync()
            self._maybe_ai()
        elif t == "reset":
            self._new_game()
            self._sync()
            self._maybe_ai()
        elif t == "retry":
            self._maybe_ai()
