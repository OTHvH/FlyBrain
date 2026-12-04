import datetime
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import chess
import pytest

from flychess import elo, match_history as mh
from flychess.gui import __main__ as gui
from flychess.gui import history_view
from flychess.gui.game import result_how
from flychess.gui.theme import THEME


@pytest.fixture(autouse=True)
def isolated_history(tmp_path, monkeypatch):
    monkeypatch.setattr(mh, "HISTORY_PATH", tmp_path / "data" / "match_history.json")


def test_append_and_load(tmp_path, monkeypatch):
    monkeypatch.setattr(mh, "HISTORY_PATH", tmp_path / "data" / "match_history.json")
    mh.append({"result": "loss", "player_elo_after": 1168})
    history = mh.load()
    assert len(history) == 1
    assert history[0]["result"] == "loss"


def test_load_missing_returns_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(mh, "HISTORY_PATH", tmp_path / "data" / "missing.json")
    assert mh.load() == []


def test_load_corrupt_returns_empty_preserves_file(tmp_path, monkeypatch):
    path = tmp_path / "data" / "match_history.json"
    path.parent.mkdir()
    path.write_text("not json", encoding="utf-8")
    monkeypatch.setattr(mh, "HISTORY_PATH", path)
    assert mh.load() == []
    assert path.read_text(encoding="utf-8") == "not json"


def test_last_n_elos_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(mh, "HISTORY_PATH", tmp_path / "data" / "missing.json")
    assert mh.last_n_elos() == []


def test_last_n_elos_order(tmp_path, monkeypatch):
    monkeypatch.setattr(mh, "HISTORY_PATH", tmp_path / "data" / "match_history.json")
    mh.append({"player_elo_after": 1200, "timestamp": "2026-01-01T00:00:00Z"})
    mh.append({"player_elo_after": 1168, "timestamp": "2026-01-02T00:00:00Z"})
    pairs = mh.last_n_elos()
    assert pairs[0][0] == 1200
    assert pairs[1][0] == 1168
    assert mh.load()[0]["player_elo_after"] == 1168
    assert mh.last_n_elos(1) == [(1168, "2026-01-02T00:00:00Z")]
    assert mh.last_n_elos(0) == []


@pytest.mark.parametrize("contents", [b"not json", b"{}", b"null", b"[1]", b"\xff"])
def test_append_refuses_corrupt_history(contents):
    mh.HISTORY_PATH.parent.mkdir()
    mh.HISTORY_PATH.write_bytes(contents)
    assert mh.load() == []
    with pytest.raises(ValueError):
        mh.append({"result": "win"})
    assert mh.HISTORY_PATH.read_bytes() == contents
    assert not mh.HISTORY_PATH.with_suffix(".tmp").exists()


def test_append_replaces_atomically_and_preserves_previous_file_on_failure():
    mh.append({"result": "win"})
    original = mh.HISTORY_PATH.read_bytes()

    def failed_replace(source, destination):
        assert source == mh.HISTORY_PATH.with_suffix(".tmp")
        assert destination == mh.HISTORY_PATH
        assert json.loads(source.read_text(encoding="utf-8"))[0]["result"] == "loss"
        assert destination.read_bytes() == original
        raise OSError("disk unavailable")

    with patch("pathlib.Path.replace", failed_replace), pytest.raises(OSError):
        mh.append({"result": "loss"})
    assert mh.HISTORY_PATH.read_bytes() == original
    assert not mh.HISTORY_PATH.with_suffix(".tmp").exists()


def test_last_n_elos_limits_to_twenty_and_skips_partial_entries():
    for index in range(25):
        mh.append({"player_elo_after": 1200 + index, "timestamp": str(index)})
    mh.append({"result": "draw"})
    mh.append({"player_elo_after": 999})
    assert mh.last_n_elos() == [(1200 + index, str(index)) for index in range(5, 25)]


@pytest.mark.parametrize("fen, resigned, expected", [
    ("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3", False, "checkmate"),
    ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", False, "draw_stalemate"),
    ("8/8/8/8/8/2k5/8/R3K3 w - - 100 51", False, "draw_50move"),
    ("7k/8/6K1/8/8/8/8/8 w - - 0 1", False, "draw_insufficient"),
    (chess.STARTING_FEN, True, "resign"),
    (chess.STARTING_FEN, False, "draw_agreed"),
])
def test_result_how_from_board(fen, resigned, expected):
    assert result_how(chess.Board(fen), resigned) == expected


def test_result_how_repetition_including_claim_on_next_move():
    board = chess.Board()
    for move in ("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"):
        board.push_uci(move)
    assert not board.is_repetition()
    assert result_how(board) == "draw_repetition"
    board.push_uci("f6g8")
    assert board.is_repetition()
    assert result_how(board) == "draw_repetition"


@pytest.fixture
def headless_ui(monkeypatch):
    from matplotlib.backends import backend_tkagg

    monkeypatch.setattr(backend_tkagg, "FigureCanvasTkAgg", Mock())
    window = Mock()
    window.winfo_reqwidth.return_value = 300
    window.winfo_reqheight.return_value = 200
    labels = Mock()
    text = Mock()
    monkeypatch.setattr(gui.tk, "Toplevel", Mock(return_value=window))
    monkeypatch.setattr(gui.tk, "Label", labels)
    monkeypatch.setattr(gui.tk, "Frame", Mock())
    monkeypatch.setattr(gui.tk, "Text", Mock(return_value=text))
    monkeypatch.setattr(gui.ttk, "Scrollbar", Mock())
    monkeypatch.setattr(gui, "styled_button", Mock())
    monkeypatch.setattr(history_view, "styled_button", Mock())
    return SimpleNamespace(window=window, labels=labels, text=text)


@pytest.fixture
def game_app(tmp_path, monkeypatch, headless_ui):
    monkeypatch.setattr(gui, "PROJECT_ROOT", tmp_path)
    app = gui.ChessApp.__new__(gui.ChessApp)
    app.board = chess.Board()
    app.human = chess.WHITE
    app.resigned = False
    app.result_recorded = False
    app.rating_error = None
    app.active_opponent = "Fly model"
    app.player_elo, app.fly_elo, app.elo_history = 1200, 1150, []
    app._current_opening = "—"
    app.root = Mock()
    app.root.winfo_rootx.return_value = app.root.winfo_rooty.return_value = 0
    app.root.winfo_width.return_value = app.root.winfo_height.return_value = 800
    app.player_elo_label = Mock()
    app.refresh_fly_reference = Mock()
    return app


@pytest.mark.parametrize("score, color, result, baseline", [
    (0.0, chess.WHITE, "loss", False),
    (1.0, chess.BLACK, "win", False),
    (0.5, chess.WHITE, "draw", False),
    (0.0, chess.WHITE, "loss", True),
])
def test_game_end_records_once_after_rating_update(game_app, tmp_path, score, color, result, baseline):
    app = game_app
    app.human = color
    if score == .5:
        app.board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    else:
        for move in ("f2f3", "e7e5", "g2g4", "d8h4"):
            app.board.push_uci(move)
    if baseline:
        app.active_opponent = "Baseline heuristic"
    app._on_game_over(score)
    app._on_game_over(score)
    history = mh.load()
    assert len(history) == 1
    entry = history[0]
    new_player, new_fly = (1200, 1150) if baseline else elo.update(1200, 1150, score)
    assert entry == {
        "timestamp": entry["timestamp"],
        "result": result,
        "result_how": "draw_stalemate" if score == .5 else "checkmate",
        "player_elo_before": 1200, "player_elo_after": new_player,
        "fly_elo_before": 1150, "fly_elo_after": new_fly,
        "elo_change": new_player - 1200,
        "move_count": 0 if score == .5 else 4,
        "ply_count": 0 if score == .5 else 4,
        "opening": "—",
        "played_as": "white" if color else "black",
        **app.game_record(score),
    }
    assert entry["timestamp"].endswith("Z")
    assert datetime.datetime.fromisoformat(entry["timestamp"].replace("Z", "+00:00")).utcoffset() == datetime.timedelta(0)
    assert (app.player_elo, app.fly_elo) == (new_player, new_fly)
    if baseline:
        assert not (tmp_path / "data" / "elo.json").exists()
    else:
        assert elo.load_data(tmp_path / "data" / "elo.json")["player"] == new_player


def test_resignation_records_current_opening(game_app):
    for move in ("e2e4", "c7c5"):
        game_app.board.push_uci(move)
    game_app.refresh_history()
    game_app.resigned = True
    game_app._on_game_over(0.0)
    entry = mh.load()[0]
    assert entry["result_how"] == "resign"
    assert entry["opening"] == "Sicilian Defense"
    assert entry["move_count"] == 2


def test_rating_save_failure_records_unchanged_ratings(game_app):
    with patch.object(elo, "save", side_effect=OSError("read-only")):
        game_app._on_game_over(1.0)
    entry = mh.load()[0]
    assert entry["player_elo_before"] == entry["player_elo_after"] == 1200
    assert entry["fly_elo_before"] == entry["fly_elo_after"] == 1150
    assert entry["elo_change"] == 0


def test_corrupt_history_preserved_and_error_shown_at_game_end(game_app, headless_ui):
    mh.HISTORY_PATH.parent.mkdir()
    mh.HISTORY_PATH.write_text("not json", encoding="utf-8")
    game_app._on_game_over(1.0)
    assert mh.HISTORY_PATH.read_text(encoding="utf-8") == "not json"
    assert any("Could not save match history" in call.kwargs.get("text", "")
               for call in headless_ui.labels.call_args_list)
    assert game_app.result_recorded


def history_entry(rating=1168, result="loss"):
    return {
        "timestamp": "2026-01-01T00:00:00Z", "result": result, "result_how": "checkmate",
        "player_elo_before": 1200, "player_elo_after": rating,
        "elo_change": rating - 1200, "played_as": "white", "move_count": 34,
        "opening": "Sicilian Defense",
    }


def test_history_window_reloads_disk_and_displays_tagged_entries(headless_ui):
    history_view.show_match_history(Mock())
    labels = [call.kwargs.get("text", "") for call in headless_ui.labels.call_args_list]
    assert "Play more games to see your rating chart" in labels
    assert "Total: 0  |  W 0  D 0  L 0  |  Best: —  Worst: —" in labels
    mh.append(history_entry())
    history_view.show_match_history(Mock())
    headless_ui.window.title.assert_called_with("Match History")
    headless_ui.window.geometry.assert_called_with("600x420")
    headless_ui.text.insert.assert_called_once_with(
        gui.tk.END,
        "#1  2026-01-01  White  Loss  (checkmate)  1200→1168 (-32)  34 half-moves  Sicilian Defense\n",
        ("loss_tag",),
    )
    headless_ui.text.configure.assert_called_with(state=gui.tk.DISABLED)
    for tag, color in (("win_tag", "ACCENT"), ("draw_tag", "ACCENT_GOLD"), ("loss_tag", "ACCENT_RED")):
        headless_ui.text.tag_configure.assert_any_call(tag, foreground=THEME[color])
    assert any(call.kwargs.get("text") == "Total: 1  |  W 0  D 0  L 1  |  Best: 1168  Worst: 1168"
               for call in headless_ui.labels.call_args_list)


@pytest.mark.parametrize("measurement", [None, {"measured_elo": 1320}, {"measured_elo": None}])
def test_history_chart_uses_latest_twenty_and_optional_conditional_estimate(tmp_path, headless_ui, measurement):
    from matplotlib.backends import backend_tkagg

    for index in range(25):
        mh.append(history_entry(1200 + index, ("win", "draw", "loss")[index % 3]))
    path = tmp_path / "fly_elo_measured.json"
    if measurement is not None:
        path.write_text(json.dumps(measurement), encoding="utf-8")
    with patch.object(backend_tkagg, "FigureCanvasTkAgg") as canvas:
        history_view.show_match_history(Mock(), path)
    figure = canvas.call_args.args[0]
    axes = figure.axes[0]
    assert list(axes.lines[0].get_ydata()) == list(range(1205, 1225))
    assert list(axes.lines[0].get_xdata()) == list(range(1, 21))
    assert axes.lines[0].get_color() == THEME["ACCENT"]
    assert axes.get_ylabel() == "Local rating (uncalibrated)"
    assert list(figure.get_size_inches()) == [6, 1.6]
    assert figure.dpi == 100
    if measurement == {"measured_elo": 1320}:
        assert list(axes.lines[1].get_ydata()) == [1320, 1320]
        assert axes.lines[1].get_linestyle() == "--"
        assert axes.lines[1].get_label() == "Fly estimate (conditional)"
        assert axes.lines[1].get_color() == THEME["ACCENT_GOLD"]
    else:
        assert len(axes.lines) == 1
    canvas.return_value.draw.assert_called_once()
    assert any(call.kwargs.get("text") == "Total: 25  |  W 9  D 8  L 8  |  Best: 1224  Worst: 1200"
               for call in headless_ui.labels.call_args_list)


def test_conditional_estimate_load_does_not_depend_on_local_ratings(tmp_path):
    (tmp_path / "elo.json").write_text("corrupt local ratings", encoding="utf-8")
    path = tmp_path / "fly_elo_measured.json"
    path.write_text('{"measured_elo": 1320, "is_estimate": true}', encoding="utf-8")
    assert elo.load_measurement(path) == (1320, True)
