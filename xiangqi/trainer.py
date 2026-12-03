"""Self-play reinforcement learning trainer (TD-Leaf(lambda) + Arena Elo progression)."""

from __future__ import annotations

import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from .ai import XiangqiAI
from .brain import BotBrain, default_weights
from .engine import BLACK, RED, XiangqiBoard, move_to_uci


class SelfLearningTrainer:
    """Manages background self-play training, arena benchmarking, and human-game learning."""

    def __init__(self, brain: BotBrain) -> None:
        self.brain = brain
        self.lock = threading.RLock()
        self.thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()

        # Live telemetry for UI
        self.is_training: bool = False
        self.target_games: int = 0
        self.completed_games: int = 0
        self.search_depth: int = 2
        self.current_ply: int = 0
        self.current_fen: str = XiangqiBoard().to_fen()
        self.last_td_error: float = 0.0
        self.last_arena_score: Optional[str] = None
        self.recent_logs: List[str] = []
        self.checkpoint_weights: List[float] = default_weights()

    def _log(self, msg: str) -> None:
        with self.lock:
            self.recent_logs.append(msg)
            if len(self.recent_logs) > 25:
                self.recent_logs = self.recent_logs[-25:]

    def get_status(self) -> Dict:
        with self.lock:
            return {
                "is_training": self.is_training,
                "target_games": self.target_games,
                "completed_games": self.completed_games,
                "search_depth": self.search_depth,
                "current_ply": self.current_ply,
                "current_fen": self.current_fen,
                "last_td_error": round(self.last_td_error, 4),
                "last_arena_score": self.last_arena_score,
                "recent_logs": list(self.recent_logs),
            }

    def start(self, num_games: int = 12, depth: int = 2) -> bool:
        with self.lock:
            if self.is_training:
                return False
            self.stop_event.clear()
            self.is_training = True
            self.target_games = max(1, min(200, int(num_games)))
            self.completed_games = 0
            self.search_depth = max(1, min(4, int(depth)))
            self.current_ply = 0
            self._log(f"Bắt đầu tự đấu {self.target_games} ván (độ sâu {self.search_depth})...")

            self.thread = threading.Thread(target=self._run_loop, daemon=True)
            self.thread.start()
            return True

    def stop(self) -> None:
        self.stop_event.set()
        self._log("Đang dừng huấn luyện sau nước đi hiện tại...")

    def _play_self_game(self, depth: int) -> Tuple[float, int, float]:
        board = XiangqiBoard()
        ai = XiangqiAI(self.brain)
        leaf_features: List[np.ndarray] = []
        leaf_scores: List[float] = []
        opening_moves: List[Tuple[int, str]] = []

        max_plies = 96
        result: Optional[int] = None

        for ply in range(max_plies):
            if self.stop_event.is_set():
                break

            result = board.game_result()
            if result is not None:
                break

            # Slight exploration in the opening so self-play discovers diverse lines
            explore_temp = 90.0 if ply < 6 else (35.0 if ply < 12 else 0.0)
            res = ai.search(
                board,
                max_depth=depth,
                time_limit_sec=0.45 if depth <= 2 else 0.9,
                use_book=False,
                explore_temp=explore_temp,
            )
            if res.move is None:
                result = -board.turn
                break

            if res.leaf_features is not None:
                leaf_features.append(res.leaf_features)
                leaf_scores.append(res.leaf_score_red)

            opening_moves.append((board.zobrist, move_to_uci(res.move)))
            board.make_move(res.move)

            with self.lock:
                self.current_ply = ply + 1
                self.current_fen = board.to_fen()

        if result is None:
            # Adjudicate decisive material/eval advantage at ply cap to give clean learning signal
            with self.brain.lock:
                final_eval = BotBrain.evaluate_red_fast(board, self.brain.weights)
            if final_eval > 320:
                outcome_red = 0.75
            elif final_eval < -320:
                outcome_red = -0.75
            else:
                outcome_red = 0.0
        else:
            outcome_red = float(result)

        # TD-Leaf(lambda) update
        td_err = self.brain.td_leaf_update(leaf_features, leaf_scores, outcome_red, lr=0.45, lam=0.7)
        self.brain.record_opening_experience(opening_moves, outcome_red, max_plies=16)

        with self.brain.lock:
            self.brain.self_play_games += 1
            if outcome_red > 0.3:
                self.brain.self_red_wins += 1
            elif outcome_red < -0.3:
                self.brain.self_black_wins += 1
            else:
                self.brain.self_draws += 1
            self.brain.xp += 18 + depth * 6

        return outcome_red, len(opening_moves), td_err

    def _run_arena_benchmark(self, games: int = 2) -> float:
        """Play mini-match between current learned weights and baseline weights (alternating colors)."""
        with self.brain.lock:
            cur_w = list(self.brain.weights)
        base_w = list(self.checkpoint_weights)

        ai_cur = XiangqiAI(None)
        ai_base = XiangqiAI(None)
        cur_points = 0.0

        for g in range(games):
            if self.stop_event.is_set():
                break
            cur_is_red = (g % 2 == 0)
            board = XiangqiBoard()
            res: Optional[int] = None
            for ply in range(80):
                if self.stop_event.is_set():
                    break
                res = board.game_result()
                if res is not None:
                    break
                is_cur_turn = (board.turn == RED) == cur_is_red
                engine = ai_cur if is_cur_turn else ai_base
                w = cur_w if is_cur_turn else base_w
                # Add tiny tie-breaking noise in first 2 plies
                sr = engine.search(
                    board,
                    max_depth=2,
                    time_limit_sec=0.25,
                    weights=w,
                    use_book=is_cur_turn,
                    explore_temp=20.0 if ply < 2 else 0.0,
                )
                if sr.move is None:
                    res = -board.turn
                    break
                board.make_move(sr.move)

            if res is None:
                sc = BotBrain.evaluate_red_fast(board, cur_w)
                if (sc > 250 and cur_is_red) or (sc < -250 and not cur_is_red):
                    cur_points += 0.75
                elif (sc < -250 and cur_is_red) or (sc > 250 and not cur_is_red):
                    cur_points += 0.25
                else:
                    cur_points += 0.5
            else:
                if (res == RED and cur_is_red) or (res == BLACK and not cur_is_red):
                    cur_points += 1.0
                elif res == 0:
                    cur_points += 0.5

        score_ratio = cur_points / max(1, games)
        # Update Elo based on arena performance against baseline (1000 Elo reference)
        with self.brain.lock:
            expected = 1.0 / (1.0 + 10.0 ** ((1000.0 - self.brain.elo) / 400.0))
            delta_elo = 36.0 * (score_ratio - expected)
            # Slight positive learning drift when winning >= 50% against baseline
            if score_ratio >= 0.5:
                delta_elo = max(delta_elo, 6.0 * (score_ratio - 0.35))
            self.brain.elo = max(850.0, min(2600.0, self.brain.elo + delta_elo))
            if score_ratio >= 0.65:
                self.brain.xp += 35
            self.brain.elo_history.append({
                "step": self.brain.self_play_games + self.brain.human_games,
                "elo": round(self.brain.elo, 1),
                "xp": self.brain.xp,
            })
        return score_ratio

    def _run_loop(self) -> None:
        try:
            for i in range(self.target_games):
                if self.stop_event.is_set():
                    break
                outcome, plies, td_err = self._play_self_game(self.search_depth)
                with self.lock:
                    self.completed_games = i + 1
                    self.last_td_error = td_err

                res_txt = "Đỏ thắng" if outcome > 0.3 else ("Đen thắng" if outcome < -0.3 else "Hòa")
                self._log(f"Ván {i + 1}/{self.target_games}: {res_txt} ({plies} nước, TD-err={td_err:.3f})")

                # Run arena evaluation every 4 games or at the end
                if (i + 1) % 4 == 0 or (i + 1) == self.target_games:
                    if not self.stop_event.is_set():
                        ratio = self._run_arena_benchmark(games=2)
                        with self.lock:
                            self.last_arena_score = f"{int(ratio * 100)}% vs Chuẩn"
                        self._log(
                            f"Đấu kiểm định: đạt {int(ratio * 100)}% · Elo hiện tại: {round(self.brain.elo, 1)}"
                        )
                    self.brain.save()

            self.brain.save()
            self._log("Hoàn tất phiên tự học! Đã lưu não AI.")
        except Exception as exc:
            self._log(f"Lỗi huấn luyện: {exc}")
        finally:
            with self.lock:
                self.is_training = False

    def learn_from_human_game(
        self,
        trace_features: List[np.ndarray],
        trace_scores_red: List[float],
        opening_moves: List[Tuple[int, str]],
        outcome_red: float,
        bot_color: int,
    ) -> Dict[str, float]:
        """Learn from a completed game against the human player."""
        td_err = 0.0
        if trace_features:
            td_err = self.brain.td_leaf_update(
                trace_features,
                trace_scores_red,
                outcome_red,
                lr=0.55,
                lam=0.75,
            )
        if opening_moves:
            self.brain.record_opening_experience(opening_moves, outcome_red, max_plies=16)

        with self.brain.lock:
            self.brain.human_games += 1
            bot_won = (outcome_red > 0.3 and bot_color == RED) or (outcome_red < -0.3 and bot_color == BLACK)
            bot_lost = (outcome_red > 0.3 and bot_color == BLACK) or (outcome_red < -0.3 and bot_color == RED)
            if bot_won:
                self.brain.human_wins += 1
                self.brain.elo += 14.0
                self.brain.xp += 45
            elif bot_lost:
                self.brain.human_losses += 1
                # Losing teaches the bot even more XP!
                self.brain.elo = max(850.0, self.brain.elo - 6.0)
                self.brain.xp += 35
            else:
                self.brain.human_draws += 1
                self.brain.elo += 4.0
                self.brain.xp += 25

            self.brain.elo_history.append({
                "step": self.brain.self_play_games + self.brain.human_games,
                "elo": round(self.brain.elo, 1),
                "xp": self.brain.xp,
            })
        self.brain.save()
        return {"td_error": round(td_err, 4), "elo": round(self.brain.elo, 1), "xp": self.brain.xp}
