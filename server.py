"""Web server and REST API for the self-learning Xiangqi (Cờ Tướng) web app."""

from __future__ import annotations

import json
import mimetypes
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import numpy as np

from xiangqi.ai import BOT_LEVELS, DEFAULT_BOT_LEVEL, XiangqiAI, get_bot_level
from xiangqi.brain import BotBrain
from xiangqi.engine import (
    BLACK,
    BOARD_SIZE,
    RED,
    XiangqiBoard,
    move_to_uci,
    uci_to_move,
)
from xiangqi.trainer import SelfLearningTrainer

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(ROOT_DIR, "static")
CHESS_DIR = os.path.join(ROOT_DIR, "chess")
MODEL_PATH = os.path.join(ROOT_DIR, "models", "bot_brain.json")


class GameSession:
    """Thread-safe state for the current human-vs-bot game and AI learning trace."""

    def __init__(self, brain: BotBrain, trainer: SelfLearningTrainer) -> None:
        self.lock = threading.RLock()
        self.brain = brain
        self.trainer = trainer
        self.ai = XiangqiAI(brain)
        self.board = XiangqiBoard()
        self.game_mode: str = "bot"  # "bot" or "pvp"
        self.human_color: int = RED
        self.bot_level: str = DEFAULT_BOT_LEVEL
        self.search_depth: int = get_bot_level(self.bot_level)["depth"]
        self.learn_from_human: bool = True

        self.move_history: List[Dict[str, Any]] = []
        self.eval_red_cp: int = 0
        self.resigned_winner: Optional[int] = None
        self.learned_this_game: bool = False
        self.last_learning_report: Optional[Dict[str, Any]] = None

        self.trace_features: List[np.ndarray] = []
        self.trace_scores_red: List[float] = []
        self.opening_moves: List[Tuple[int, str]] = []

    @staticmethod
    def normalize_game_mode(mode: Any) -> str:
        if str(mode or "").strip().lower() in ("pvp", "2p", "two_player", "human"):
            return "pvp"
        return "bot"

    def set_game_mode(self, mode: Any) -> None:
        with self.lock:
            self.game_mode = self.normalize_game_mode(mode)

    def set_bot_level(self, level_key: Any, depth_override: Optional[int] = None) -> None:
        with self.lock:
            cfg = get_bot_level(level_key)
            self.bot_level = cfg["id"]
            if depth_override is not None:
                self.search_depth = max(1, min(5, int(depth_override)))
            else:
                self.search_depth = int(cfg["depth"])

    def new_game(
        self,
        human_color: int = RED,
        depth: Optional[int] = None,
        learn: Optional[bool] = None,
        bot_level: Optional[Any] = None,
        game_mode: Optional[Any] = None,
    ) -> None:
        with self.lock:
            self.board = XiangqiBoard()
            if game_mode is not None:
                self.game_mode = self.normalize_game_mode(game_mode)
            self.human_color = human_color
            if bot_level is not None:
                self.set_bot_level(bot_level, depth_override=depth)
            elif depth is not None:
                self.search_depth = max(1, min(5, int(depth)))
            if learn is not None:
                self.learn_from_human = bool(learn)
            self.move_history = []
            self.eval_red_cp = 0
            self.resigned_winner = None
            self.learned_this_game = False
            self.last_learning_report = None
            self.trace_features = []
            self.trace_scores_red = []
            self.opening_moves = []

    def _current_result(self) -> Optional[int]:
        if self.resigned_winner is not None:
            return self.resigned_winner
        return self.board.game_result()

    def _maybe_finish_and_learn(self, result: Optional[int]) -> None:
        if self.game_mode == "pvp":
            return
        if result is None or self.learned_this_game or not self.learn_from_human:
            return
        self.learned_this_game = True
        bot_color = -self.human_color
        report = self.trainer.learn_from_human_game(
            self.trace_features,
            self.trace_scores_red,
            self.opening_moves,
            float(result),
            bot_color,
        )
        self.last_learning_report = {
            "outcome": "Đỏ thắng" if result == RED else ("Đen thắng" if result == BLACK else "Hòa"),
            **report,
        }

    def apply_human_move(self, move: Tuple[int, int]) -> Tuple[bool, str]:
        with self.lock:
            if self._current_result() is not None:
                return False, "Ván cờ đã kết thúc."
            if self.game_mode != "pvp" and self.board.turn != self.human_color:
                return False, "Chưa tới lượt của bạn."
            legal = self.board.generate_legal_moves()
            if move not in legal:
                return False, "Nước đi không hợp lệ theo luật Cờ Tướng."

            vi_text = self.board.format_move_vi(move)
            piece = self.board.board[move[0]]
            captured = self.board.board[move[1]]
            side = self.board.turn
            z_before = self.board.zobrist

            self.board.make_move(move)
            self.opening_moves.append((z_before, move_to_uci(move)))

            with self.brain.lock:
                static_red = BotBrain.evaluate_red_fast(self.board, self.brain.weights)
            self.eval_red_cp = static_red

            # Record human move position feature for TD-Leaf learning
            self.trace_features.append(BotBrain.extract_features(self.board))
            self.trace_scores_red.append(float(static_red))

            self.move_history.append({
                "ply": len(self.move_history) + 1,
                "uci": move_to_uci(move),
                "vi": vi_text,
                "from_sq": move[0],
                "to_sq": move[1],
                "piece": piece,
                "captured": captured,
                "side": "red" if side == RED else "black",
                "eval_red_cp": static_red,
                "from_book": False,
            })

            res = self._current_result()
            self._maybe_finish_and_learn(res)
            return True, "OK"

    def run_bot_move(self) -> Tuple[bool, str]:
        with self.lock:
            if self._current_result() is not None:
                return False, "Ván cờ đã kết thúc."
            if self.game_mode == "pvp":
                return False, "Đang ở chế độ đấu 2 người."
            if self.board.turn == self.human_color:
                return False, "Đang là lượt của người chơi."

            cfg = get_bot_level(self.bot_level)
            depth_budget = {1: 0.3, 2: 0.7, 3: 1.4, 4: 2.8, 5: 4.5}.get(self.search_depth, 1.4)
            time_budget = cfg["time_limit_sec"] if self.search_depth == cfg["depth"] else depth_budget
            sr = self.ai.search(
                self.board,
                max_depth=self.search_depth,
                time_limit_sec=time_budget,
                use_book=cfg["use_book"],
                explore_temp=cfg["explore_temp"],
                q_max_ply=cfg["q_max_ply"],
                eval_noise=cfg["eval_noise"],
                blunder_rate=cfg["blunder_rate"],
            )
            if sr.move is None:
                res = -self.board.turn
                self._maybe_finish_and_learn(res)
                return False, "Bot hết nước đi."

            move = sr.move
            vi_text = self.board.format_move_vi(move)
            piece = self.board.board[move[0]]
            captured = self.board.board[move[1]]
            side = self.board.turn
            z_before = self.board.zobrist

            # Format PV in Vietnamese notation for inspection
            pv_vi: List[str] = []
            tmp_b = self.board.clone()
            for pm in sr.pv[:4]:
                if pm in tmp_b.generate_legal_moves():
                    pv_vi.append(tmp_b.format_move_vi(pm))
                    tmp_b.make_move(pm)
                else:
                    break

            self.board.make_move(move)
            self.opening_moves.append((z_before, move_to_uci(move)))
            if sr.leaf_features is not None:
                self.trace_features.append(sr.leaf_features)
                self.trace_scores_red.append(sr.leaf_score_red)

            self.eval_red_cp = sr.score_red_cp
            self.move_history.append({
                "ply": len(self.move_history) + 1,
                "uci": move_to_uci(move),
                "vi": vi_text,
                "from_sq": move[0],
                "to_sq": move[1],
                "piece": piece,
                "captured": captured,
                "side": "red" if side == RED else "black",
                "eval_red_cp": sr.score_red_cp,
                "nodes": sr.nodes,
                "elapsed_ms": sr.elapsed_ms,
                "depth": sr.depth,
                "pv_vi": pv_vi,
                "from_book": sr.from_book,
                "bot_level": self.bot_level,
            })

            res = self._current_result()
            self._maybe_finish_and_learn(res)
            return True, "OK"

    def get_hint(self) -> Dict[str, Any]:
        with self.lock:
            if self._current_result() is not None:
                return {"error": "Ván cờ đã kết thúc."}
            sr = self.ai.search(
                self.board,
                max_depth=max(2, self.search_depth),
                time_limit_sec=1.2,
                use_book=True,
            )
            if sr.move is None:
                return {"error": "Không có nước đi hợp lệ."}
            vi = self.board.format_move_vi(sr.move)
            return {
                "from_sq": sr.move[0],
                "to_sq": sr.move[1],
                "uci": move_to_uci(sr.move),
                "vi": vi,
                "score_red_cp": sr.score_red_cp,
                "depth": sr.depth,
                "nodes": sr.nodes,
            }

    def undo(self) -> Tuple[bool, str]:
        with self.lock:
            if not self.move_history:
                return False, "Chưa có nước đi để hoàn tác."
            # In PvP undo 1 ply; in Bot mode undo until human's turn (up to 2 plies)
            if self.game_mode == "pvp":
                steps = 1
            else:
                steps = 2 if (self.board.turn == self.human_color and len(self.move_history) >= 2) else 1
            for _ in range(steps):
                if self.move_history:
                    self.board.undo_move()
                    self.move_history.pop()
                    if self.opening_moves:
                        self.opening_moves.pop()
                    if self.trace_features:
                        self.trace_features.pop()
                    if self.trace_scores_red:
                        self.trace_scores_red.pop()
            self.resigned_winner = None
            self.learned_this_game = False
            self.eval_red_cp = self.move_history[-1]["eval_red_cp"] if self.move_history else 0
            return True, "Đã đi lại."

    def resign(self) -> None:
        with self.lock:
            if self._current_result() is not None:
                return
            if self.game_mode == "pvp":
                self.resigned_winner = -self.board.turn
            else:
                self.resigned_winner = -self.human_color
                self._maybe_finish_and_learn(self.resigned_winner)

    def to_dict(self) -> Dict[str, Any]:
        with self.lock:
            res = self._current_result()
            legal_moves = []
            if res is None:
                for m in self.board.generate_legal_moves():
                    legal_moves.append({"from_sq": m[0], "to_sq": m[1], "uci": move_to_uci(m)})

            last_move = self.move_history[-1] if self.move_history else None
            return {
                "board": list(self.board.board),
                "fen": self.board.to_fen(),
                "turn": "red" if self.board.turn == RED else "black",
                "game_mode": self.game_mode,
                "human_color": "red" if self.human_color == RED else "black",
                "bot_level": self.bot_level,
                "bot_level_info": get_bot_level(self.bot_level),
                "bot_levels": BOT_LEVELS,
                "search_depth": self.search_depth,
                "learn_from_human": self.learn_from_human,
                "in_check": {
                    "red": self.board.is_in_check(RED),
                    "black": self.board.is_in_check(BLACK),
                },
                "game_result": (
                    "red" if res == RED else ("black" if res == BLACK else ("draw" if res == 0 else None))
                ),
                "resigned": self.resigned_winner is not None,
                "legal_moves": legal_moves,
                "last_move": last_move,
                "move_history": self.move_history,
                "eval_red_cp": self.eval_red_cp,
                "last_learning_report": self.last_learning_report,
                "bot": self.brain.get_summary(),
                "training": self.trainer.get_status(),
            }


BRAIN = BotBrain(MODEL_PATH)
TRAINER = SelfLearningTrainer(BRAIN)
SESSION = GameSession(BRAIN, TRAINER)


class XiangqiHandler(BaseHTTPRequestHandler):
    """HTTP handler serving static frontend assets and JSON API routes."""

    def log_message(self, format: str, *args: Any) -> None:
        # Keep console logs clean
        pass

    def _send_json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _serve_file(self, file_path: str) -> None:
        if not os.path.isfile(file_path):
            self.send_error(404, "Not Found")
            return
        mime, _ = mimetypes.guess_type(file_path)
        if file_path.endswith(".js"):
            mime = "application/javascript; charset=utf-8"
        elif file_path.endswith(".css"):
            mime = "text/css; charset=utf-8"
        elif file_path.endswith(".html"):
            mime = "text/html; charset=utf-8"
        elif file_path.endswith(".mp4"):
            mime = "video/mp4"

        file_size = os.path.getsize(file_path)
        range_header = self.headers.get("Range")
        if range_header and range_header.startswith("bytes="):
            try:
                range_spec = range_header[len("bytes="):].split(",")[0].strip()
                start_s, end_s = range_spec.split("-", 1)
                start = int(start_s) if start_s else 0
                end = int(end_s) if end_s else file_size - 1
                if start < 0 or end >= file_size or start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.end_headers()
                    return
                length = end - start + 1
                with open(file_path, "rb") as f:
                    f.seek(start)
                    chunk = f.read(length)
                self.send_response(206)
                self.send_header("Content-Type", mime or "application/octet-stream")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Cache-Control", "public, max-age=86400")
                self.end_headers()
                self.wfile.write(chunk)
                return
            except ValueError:
                pass

        with open(file_path, "rb") as f:
            content = f.read()
        self.send_response(200)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(len(content)))
        if file_path.endswith(".mp4"):
            self.send_header("Cache-Control", "public, max-age=86400")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            self._serve_file(os.path.join(ROOT_DIR, "index.html"))
            return
        if path.startswith("/static/"):
            rel = os.path.normpath(path[len("/static/"):]).lstrip("\\/")
            full = os.path.abspath(os.path.join(STATIC_DIR, rel))
            if not full.startswith(os.path.abspath(STATIC_DIR)):
                self.send_error(403, "Forbidden")
                return
            self._serve_file(full)
            return
        if path.startswith("/chess/"):
            rel = os.path.normpath(path[len("/chess/"):]).lstrip("\\/")
            full = os.path.abspath(os.path.join(CHESS_DIR, rel))
            if not full.startswith(os.path.abspath(CHESS_DIR)):
                self.send_error(403, "Forbidden")
                return
            self._serve_file(full)
            return

        if path == "/api/state":
            self._send_json(SESSION.to_dict())
            return

        if path == "/api/train/status":
            self._send_json({
                "training": TRAINER.get_status(),
                "bot": BRAIN.get_summary(),
            })
            return

        self.send_error(404, "Not Found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json()
        except Exception:
            self._send_json({"error": "Invalid JSON"}, status=400)
            return

        if path == "/api/new-game":
            side_str = str(body.get("human_color", "red")).lower()
            human_color = BLACK if side_str == "black" else RED
            depth = body.get("depth")
            learn = body.get("learn_from_human")
            bot_level = body.get("bot_level")
            game_mode = body.get("game_mode")
            SESSION.new_game(
                human_color=human_color,
                depth=depth,
                learn=learn,
                bot_level=bot_level,
                game_mode=game_mode,
            )
            self._send_json(SESSION.to_dict())
            return

        if path == "/api/move":
            if "uci" in body:
                move = uci_to_move(str(body["uci"]))
            elif "from_sq" in body and "to_sq" in body:
                move = (int(body["from_sq"]), int(body["to_sq"]))
            else:
                self._send_json({"error": "Missing move"}, status=400)
                return
            ok, msg = SESSION.apply_human_move(move)
            if not ok:
                self._send_json({"error": msg, "state": SESSION.to_dict()}, status=400)
                return
            self._send_json(SESSION.to_dict())
            return

        if path == "/api/bot-move":
            ok, msg = SESSION.run_bot_move()
            if not ok:
                self._send_json({"error": msg, "state": SESSION.to_dict()}, status=400)
                return
            self._send_json(SESSION.to_dict())
            return

        if path == "/api/hint":
            hint = SESSION.get_hint()
            self._send_json(hint)
            return

        if path == "/api/undo":
            ok, msg = SESSION.undo()
            if not ok:
                self._send_json({"error": msg}, status=400)
                return
            self._send_json(SESSION.to_dict())
            return

        if path == "/api/resign":
            SESSION.resign()
            self._send_json(SESSION.to_dict())
            return

        if path == "/api/settings":
            with SESSION.lock:
                if "game_mode" in body:
                    SESSION.set_game_mode(body["game_mode"])
                if "bot_level" in body:
                    SESSION.set_bot_level(body["bot_level"], depth_override=body.get("depth"))
                elif "depth" in body:
                    SESSION.search_depth = max(1, min(5, int(body["depth"])))
                if "learn_from_human" in body:
                    SESSION.learn_from_human = bool(body["learn_from_human"])
            self._send_json(SESSION.to_dict())
            return

        if path == "/api/train/start":
            num_games = int(body.get("num_games", 12))
            depth = int(body.get("depth", 2))
            started = TRAINER.start(num_games=num_games, depth=depth)
            self._send_json({
                "started": started,
                "training": TRAINER.get_status(),
                "bot": BRAIN.get_summary(),
            })
            return

        if path == "/api/train/stop":
            TRAINER.stop()
            self._send_json({
                "training": TRAINER.get_status(),
                "bot": BRAIN.get_summary(),
            })
            return

        if path == "/api/brain/reset":
            TRAINER.stop()
            BRAIN.reset()
            self._send_json(SESSION.to_dict())
            return

        self.send_error(404, "Not Found")


def main() -> None:
    port = int(os.environ.get("PORT", "8080"))
    host = os.environ.get("HOST", "127.0.0.1")
    server = ThreadingHTTPServer((host, port), XiangqiHandler)
    print(f"Xiangqi AI Server running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        TRAINER.stop()
        server.server_close()


if __name__ == "__main__":
    main()
