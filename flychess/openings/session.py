"""UI-independent lesson state; all continuations are matched by position."""

from dataclasses import dataclass, field

import chess

from .catalog import Lesson, load_catalog, position_key


@dataclass
class OpeningSession:
    lesson: Lesson
    mode: str = "Guided lesson"
    start: str = "Initial position"
    selected_id: str = field(init=False)
    hints_used: int = 0
    retries: int = 0
    departures: list = field(default_factory=list)
    switches: list = field(default_factory=list)
    hint_level: int = 0
    hint_position: str = ""
    # Explicit continuation against the opponent disables book play until undo.
    handoff_ply: int | None = None

    def __post_init__(self):
        if self.mode not in ("Guided lesson", "Practice game"):
            raise ValueError("Unknown opening practice mode")
        if self.start not in ("Initial position", "Key position"):
            raise ValueError("Unknown lesson start")
        self.selected_id = self.lesson.id

    def initial_board(self):
        return self.lesson.board_at(self.lesson.key_ply if self.start == "Key position" else 0)

    def next_move(self, board):
        if (self.handoff_ply is not None or self.route_reached(board)
                or board.is_game_over(claim_draw=True)):
            return None
        return self.lesson.next_move(board)

    def route_reached(self, board):
        return any(position_key(position) == self.lesson.positions[-1]
                   for position in _positions(board))

    def alternatives(self, board, move):
        after = board.copy()
        after.push(move)
        return tuple(lesson for lesson in load_catalog()
                     if lesson.id != self.lesson.id and lesson.index(after) is not None)

    def follow(self, lesson, ply):
        self.switches.append({"ply": ply, "from": self.lesson.id, "to": lesson.id})
        self.lesson = lesson

    def depart(self, board, move, expected):
        self.departures.append({"ply": len(board.move_stack) + 1,
                                "move": move.uci(), "san": board.san(move),
                                "expected": expected.uci(), "lesson_id": self.lesson.id})
        self.handoff_ply = len(board.move_stack) + 1

    def sync(self, board):
        key = position_key(board)
        if key != self.hint_position:
            self.hint_level = 0
            self.hint_position = key

    def undo_to(self, board):
        ply = len(board.move_stack)
        if self.handoff_ply is not None and ply < self.handoff_ply:
            self.handoff_ply = None
        catalog = {lesson.id: lesson for lesson in load_catalog()}
        while self.switches and self.switches[-1]["ply"] > ply:
            self.lesson = catalog[self.switches.pop()["from"]]
        self.sync(board)

    def hint(self, board):
        self.sync(board)
        move = self.next_move(board)
        if move is None:
            return "No further book move here. Use the plans below when continuing."
        self.hint_level = min(3, self.hint_level + 1)
        self.hints_used += 1
        if self.hint_level == 1:
            return self.lesson.white_plan if board.turn == chess.WHITE else self.lesson.black_plan
        if self.hint_level == 2:
            return f"Consider the {chess.piece_name(board.piece_type_at(move.from_square))} on {chess.square_name(move.from_square)}."
        return f"{board.san(move)} — {self.lesson.notes[self.lesson.index(board)]}"

    def status(self, board):
        if self.handoff_ply is not None:
            return "Continuing off-book against the selected opponent."
        index = self.lesson.index(board)
        if self.route_reached(board):
            return "Study route complete — the selected opponent takes over."
        if index is None:
            return "Outside this study route — the selected opponent takes over."
        return f"Following selected route · {index}/{len(self.lesson.moves)} half-moves"

    def record(self, board):
        return {
            "selected_id": self.selected_id, "active_id": self.lesson.id,
            "title": self.lesson.title, "catalog_version": self.lesson.version,
            "mode": self.mode, "start": self.start, "hints_used": self.hints_used,
            "retries": self.retries, "first_departure": next(iter(self.departures), None),
            "departures": list(self.departures), "switches": list(self.switches),
            "route_reached": self.route_reached(board),
        }


def _positions(board):
    replay = board.root()
    yield replay
    for move in board.move_stack:
        replay.push(move)
        yield replay
