"""Load small, curated study routes and validate every move with python-chess."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import chess


CATALOG_DIR = Path(__file__).resolve().parents[2] / "data" / "openings"
CATALOG_PATH = CATALOG_DIR / "ruy_lopez.json"
FREE_PLAY = "Free play — no opening book"


def position_key(board):
    """Ignore clocks; retain side, castling and legally relevant en passant."""
    return " ".join(board.fen(en_passant="legal").split()[:4])


@dataclass(frozen=True)
class Lesson:
    id: str
    family: str
    name: str
    key_ply: int
    white_plan: str
    black_plan: str
    caution: str
    question: str
    answer: str
    moves: tuple
    notes: tuple
    positions: tuple
    version: int
    credit: str

    @property
    def title(self):
        return f"{self.family} — {self.name}"

    def index(self, board):
        key = position_key(board)
        try:
            return self.positions.index(key)
        except ValueError:
            return None

    def next_move(self, board):
        index = self.index(board)
        if index is None or index == len(self.moves):
            return None
        move = self.moves[index]
        return move if move in board.legal_moves else None

    def board_at(self, ply):
        board = chess.Board()
        for move in self.moves[:ply]:
            board.push(move)
        return board

    def sequence(self):
        board = chess.Board()
        return board.variation_san(self.moves)


def parse_catalog(data):
    if data["version"] != 1:
        raise ValueError("Unsupported opening catalog version")
    for field in ("family", "credit"):
        if not isinstance(data[field], str) or not data[field].strip():
            raise ValueError(f"Opening catalog is missing {field}")
    if not data["lessons"]:
        raise ValueError("Opening catalog has no lessons")
    lessons = []
    ids = set()
    common = data["common"]
    for item in data["lessons"]:
        if not item["id"] or item["id"] in ids:
            raise ValueError("Opening lesson IDs must be unique and nonempty")
        ids.add(item["id"])
        board = chess.Board()
        positions, moves, notes = [position_key(board)], [], []
        for san, note in common + item["continuation"]:
            if not note.strip():
                raise ValueError(f"{item['id']}: missing move explanation")
            move = board.parse_san(san)
            moves.append(move)
            notes.append(note)
            board.push(move)
            positions.append(position_key(board))
        if not 0 < item["key_ply"] < len(moves):
            raise ValueError(f"{item['id']}: invalid key position")
        if len(set(positions)) != len(positions):
            raise ValueError(f"{item['id']}: repeated lesson position")
        for field in ("name", "white_plan", "black_plan", "caution", "question", "answer"):
            if not isinstance(item[field], str) or not item[field].strip():
                raise ValueError(f"{item['id']}: missing {field}")
        lessons.append(Lesson(
            id=item["id"], family=data["family"], name=item["name"],
            key_ply=item["key_ply"], white_plan=item["white_plan"],
            black_plan=item["black_plan"], caution=item["caution"],
            question=item["question"], answer=item["answer"],
            moves=tuple(moves), notes=tuple(notes), positions=tuple(positions),
            version=data["version"], credit=data["credit"],
        ))
    return tuple(lessons)


@lru_cache(maxsize=4)
def load_catalog(directory=CATALOG_DIR):
    """Load every family file, preserving stable lesson IDs across releases."""
    paths = sorted(Path(directory).glob("*.json"), key=lambda p: (p.name != "ruy_lopez.json", p.name))
    if not paths:
        raise ValueError(f"No opening catalogs found in {directory}")
    lessons, ids, names = [], set(), set()
    for path in paths:
        try:
            family = parse_catalog(json.loads(path.read_text(encoding="utf-8")))
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Invalid opening catalog {path.name}: {exc}") from exc
        for lesson in family:
            if lesson.id in ids or (lesson.family, lesson.name) in names:
                raise ValueError(f"Duplicate opening ID or variation in {path.name}: {lesson.id}")
            ids.add(lesson.id)
            names.add((lesson.family, lesson.name))
            lessons.append(lesson)
    return tuple(lessons)
