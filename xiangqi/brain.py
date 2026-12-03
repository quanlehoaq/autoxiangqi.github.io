"""Learnable evaluation brain, TD-Leaf(lambda) updater, and opening experience memory."""

from __future__ import annotations

import json
import math
import os
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np

from .engine import BOARD_SIZE, COLS, RED, BLACK, ROWS, XiangqiBoard

PIECE_TYPES = ("K", "A", "E", "H", "R", "C", "P")
PIECE_TO_IDX = {p: i for i, p in enumerate(PIECE_TYPES)}
MATERIAL_TYPES = ("A", "E", "H", "R", "C", "P")
MAT_TO_IDX = {p: i for i, p in enumerate(MATERIAL_TYPES)}

NUM_MAT = 6
NUM_PST = 7 * 50  # 7 piece types * 10 rows * 5 symmetric cols
NUM_POS = 12
TOTAL_FEATURES = NUM_MAT + NUM_PST + NUM_POS

PST_OFFSET = NUM_MAT
POS_OFFSET = NUM_MAT + NUM_PST

POS_FEATURE_NAMES = [
    "Nhịp đi (Tempo)",
    "Xe cột thông (Open file)",
    "Xe bán thông (Semi-open)",
    "Pháo đầu (Central cannon)",
    "Tốt qua sông (Crossed pawn)",
    "Tốt liên hoàn (Connected pawns)",
    "Sĩ hộ giá (Advisor shield)",
    "Tượng phòng thủ (Elephant shield)",
    "Tướng hở mặt (Exposed king)",
    "Mã trung tâm (Central horse)",
    "Song Pháo (Cannon battery)",
    "Tốt áp cung (Endgame pawn)",
]

LEVEL_TITLES = [
    (1, 0, "Cấp 1 · Tập sự"),
    (2, 100, "Cấp 2 · Nhập môn"),
    (3, 250, "Cấp 3 · Nghiệp dư"),
    (4, 500, "Cấp 4 · Kỳ thủ"),
    (5, 850, "Cấp 5 · Cao thủ"),
    (6, 1300, "Cấp 6 · Kiện tướng"),
    (7, 1900, "Cấp 7 · Đại sư"),
    (8, 2600, "Cấp 8 · Quốc thủ"),
    (9, 3500, "Cấp 9 · Kỳ vương"),
    (10, 4800, "Cấp 10 · Độc cô cầu bại"),
]

EVAL_SCALE = 500.0  # Centipawn scale for tanh probability mapping


def compute_level(xp: int) -> Tuple[int, str, int, int]:
    """Return (level, title, current_floor_xp, next_level_xp)."""
    cur = LEVEL_TITLES[0]
    nxt_xp = LEVEL_TITLES[1][1]
    for i, item in enumerate(LEVEL_TITLES):
        if xp >= item[1]:
            cur = item
            nxt_xp = LEVEL_TITLES[i + 1][1] if i + 1 < len(LEVEL_TITLES) else item[1] + 2000
    return cur[0], cur[2], cur[1], nxt_xp


def default_weights() -> List[float]:
    """Create baseline amateur-level weights so the bot starts functional and improves via self-play."""
    w = [0.0] * TOTAL_FEATURES

    # Baseline material values (A, E, H, R, C, P)
    base_mat = {
        "A": 180.0,
        "E": 190.0,
        "H": 390.0,
        "R": 860.0,
        "C": 430.0,
        "P": 95.0,
    }
    for p, val in base_mat.items():
        w[MAT_TO_IDX[p]] = val

    # Mild baseline PST priors (Red perspective: row 9 is home rank, row 0 is enemy back rank)
    for r in range(ROWS):
        for c5 in range(5):
            # Soldier advances become stronger after crossing river (r <= 4)
            p_idx = PST_OFFSET + PIECE_TO_IDX["P"] * 50 + r * 5 + c5
            if r <= 4:
                w[p_idx] = 25.0 + (4 - r) * 12.0 + c5 * 4.0
            else:
                w[p_idx] = 0.0

            # Horse slightly prefers central & forward squares
            h_idx = PST_OFFSET + PIECE_TO_IDX["H"] * 50 + r * 5 + c5
            w[h_idx] = (c5 * 4.0) + ((9 - r) * 2.0 if r >= 2 else -5.0)

            # Cannon slightly prefers center file (c5 == 4)
            c_idx = PST_OFFSET + PIECE_TO_IDX["C"] * 50 + r * 5 + c5
            if c5 == 4 and 4 <= r <= 7:
                w[c_idx] = 18.0

            # Chariot prefers active ranks and center-ish files
            r_idx = PST_OFFSET + PIECE_TO_IDX["R"] * 50 + r * 5 + c5
            w[r_idx] = (c5 * 2.0) + (6.0 if 2 <= r <= 6 else 0.0)

    # Positional weights
    w[POS_OFFSET + 0] = 15.0   # tempo
    w[POS_OFFSET + 1] = 22.0   # open file rook
    w[POS_OFFSET + 2] = 10.0   # semi-open rook
    w[POS_OFFSET + 3] = 20.0   # central cannon
    w[POS_OFFSET + 4] = 20.0   # crossed pawn
    w[POS_OFFSET + 5] = 14.0   # connected pawns
    w[POS_OFFSET + 6] = 18.0   # advisor shield
    w[POS_OFFSET + 7] = 12.0   # elephant shield
    w[POS_OFFSET + 8] = -35.0  # exposed king
    w[POS_OFFSET + 9] = 12.0   # central horse
    w[POS_OFFSET + 10] = 10.0  # cannon battery
    w[POS_OFFSET + 11] = 16.0  # endgame pawn advance

    return w


class BotBrain:
    """Persistent, thread-safe self-learning brain for the Xiangqi bot."""

    def __init__(self, model_path: str = "models/bot_brain.json") -> None:
        self.model_path = model_path
        self.lock = threading.RLock()
        self.weights: List[float] = default_weights()
        self.baseline_weights: List[float] = default_weights()

        # Progression & stats
        self.elo: float = 1000.0
        self.xp: int = 0
        self.self_play_games: int = 0
        self.human_games: int = 0
        self.human_wins: int = 0
        self.human_losses: int = 0
        self.human_draws: int = 0
        self.self_red_wins: int = 0
        self.self_black_wins: int = 0
        self.self_draws: int = 0
        self.learning_updates: int = 0
        self.elo_history: List[Dict[str, float]] = [{"step": 0, "elo": 1000.0, "xp": 0}]

        # Opening / experience book: str(zobrist) -> {uci_move: [visits, red_score_sum]}
        self.opening_book: Dict[str, Dict[str, List[float]]] = {}

        if os.path.exists(self.model_path):
            self.load()
        else:
            self.save()

    def reset(self) -> None:
        with self.lock:
            self.weights = default_weights()
            self.elo = 1000.0
            self.xp = 0
            self.self_play_games = 0
            self.human_games = 0
            self.human_wins = 0
            self.human_losses = 0
            self.human_draws = 0
            self.self_red_wins = 0
            self.self_black_wins = 0
            self.self_draws = 0
            self.learning_updates = 0
            self.elo_history = [{"step": 0, "elo": 1000.0, "xp": 0}]
            self.opening_book = {}
            self.save()

    def load(self) -> None:
        with self.lock:
            try:
                with open(self.model_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                loaded_w = data.get("weights", [])
                if len(loaded_w) == TOTAL_FEATURES:
                    self.weights = [float(x) for x in loaded_w]
                self.elo = float(data.get("elo", 1000.0))
                self.xp = int(data.get("xp", 0))
                self.self_play_games = int(data.get("self_play_games", 0))
                self.human_games = int(data.get("human_games", 0))
                self.human_wins = int(data.get("human_wins", 0))
                self.human_losses = int(data.get("human_losses", 0))
                self.human_draws = int(data.get("human_draws", 0))
                self.self_red_wins = int(data.get("self_red_wins", 0))
                self.self_black_wins = int(data.get("self_black_wins", 0))
                self.self_draws = int(data.get("self_draws", 0))
                self.learning_updates = int(data.get("learning_updates", 0))
                self.elo_history = data.get("elo_history", [{"step": 0, "elo": self.elo, "xp": self.xp}])
                self.opening_book = data.get("opening_book", {})
            except Exception:
                self.weights = default_weights()

    def save(self) -> None:
        with self.lock:
            parent = os.path.dirname(self.model_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp_path = self.model_path + ".tmp"
            payload = {
                "weights": [round(x, 4) for x in self.weights],
                "elo": round(self.elo, 1),
                "xp": self.xp,
                "self_play_games": self.self_play_games,
                "human_games": self.human_games,
                "human_wins": self.human_wins,
                "human_losses": self.human_losses,
                "human_draws": self.human_draws,
                "self_red_wins": self.self_red_wins,
                "self_black_wins": self.self_black_wins,
                "self_draws": self.self_draws,
                "learning_updates": self.learning_updates,
                "elo_history": self.elo_history[-120:],
                "opening_book": self.opening_book,
            }
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            os.replace(tmp_path, self.model_path)

    @staticmethod
    def extract_features(board: XiangqiBoard) -> np.ndarray:
        """Extract the full feature vector phi(s) from Red's perspective."""
        phi = np.zeros(TOTAL_FEATURES, dtype=np.float64)
        b = board.board

        red_pawn_files = [0] * COLS
        black_pawn_files = [0] * COLS
        red_rooks: List[Tuple[int, int]] = []
        black_rooks: List[Tuple[int, int]] = []
        red_cannons: List[Tuple[int, int]] = []
        black_cannons: List[Tuple[int, int]] = []
        red_advisors = 0
        black_advisors = 0
        red_elephants = 0
        black_elephants = 0
        red_non_pawn_mat = 0
        black_non_pawn_mat = 0

        for sq in range(BOARD_SIZE):
            p = b[sq]
            if not p:
                continue
            r, c = divmod(sq, COLS)
            c5 = c if c <= 4 else 8 - c
            pt = p.upper()
            p_idx = PIECE_TO_IDX[pt]

            if p.isupper():
                # Material
                if pt != "K":
                    phi[MAT_TO_IDX[pt]] += 1.0
                # PST
                phi[PST_OFFSET + p_idx * 50 + r * 5 + c5] += 1.0

                if pt == "P":
                    red_pawn_files[c] += 1
                    if r <= 4:
                        phi[POS_OFFSET + 4] += 1.0  # crossed pawn
                        # connected pawn check
                        if (c > 0 and b[sq - 1] == "P") or (c < 8 and b[sq + 1] == "P"):
                            phi[POS_OFFSET + 5] += 1.0
                elif pt == "R":
                    red_rooks.append((r, c))
                    red_non_pawn_mat += 1
                elif pt == "C":
                    red_cannons.append((r, c))
                    red_non_pawn_mat += 1
                    if c == 4:
                        phi[POS_OFFSET + 3] += 1.0
                elif pt == "H":
                    red_non_pawn_mat += 1
                    if 2 <= c <= 6 and 2 <= r <= 7:
                        phi[POS_OFFSET + 9] += 1.0
                elif pt == "A":
                    red_advisors += 1
                elif pt == "E":
                    red_elephants += 1
            else:
                if pt != "K":
                    phi[MAT_TO_IDX[pt]] -= 1.0
                mr = 9 - r
                phi[PST_OFFSET + p_idx * 50 + mr * 5 + c5] -= 1.0

                if pt == "P":
                    black_pawn_files[c] += 1
                    if r >= 5:
                        phi[POS_OFFSET + 4] -= 1.0
                        if (c > 0 and b[sq - 1] == "p") or (c < 8 and b[sq + 1] == "p"):
                            phi[POS_OFFSET + 5] -= 1.0
                elif pt == "R":
                    black_rooks.append((r, c))
                    black_non_pawn_mat += 1
                elif pt == "C":
                    black_cannons.append((r, c))
                    black_non_pawn_mat += 1
                    if c == 4:
                        phi[POS_OFFSET + 3] -= 1.0
                elif pt == "H":
                    black_non_pawn_mat += 1
                    if 2 <= c <= 6 and 2 <= r <= 7:
                        phi[POS_OFFSET + 9] -= 1.0
                elif pt == "A":
                    black_advisors += 1
                elif pt == "E":
                    black_elephants += 1

        # 0: Tempo
        phi[POS_OFFSET + 0] = 1.0 if board.turn == RED else -1.0

        # 1 & 2: Rooks on open / semi-open files
        for _, c in red_rooks:
            if red_pawn_files[c] == 0:
                if black_pawn_files[c] == 0:
                    phi[POS_OFFSET + 1] += 1.0
                else:
                    phi[POS_OFFSET + 2] += 1.0
        for _, c in black_rooks:
            if black_pawn_files[c] == 0:
                if red_pawn_files[c] == 0:
                    phi[POS_OFFSET + 1] -= 1.0
                else:
                    phi[POS_OFFSET + 2] -= 1.0

        # 6 & 7: King advisor / elephant shields
        phi[POS_OFFSET + 6] = (1.0 if red_advisors == 2 else 0.0) - (1.0 if black_advisors == 2 else 0.0)
        phi[POS_OFFSET + 7] = (1.0 if red_elephants == 2 else 0.0) - (1.0 if black_elephants == 2 else 0.0)

        # 8: Exposed king file pressure
        if board.red_king >= 0:
            rk_r, rk_c = divmod(board.red_king, COLS)
            for br, bc in black_rooks + black_cannons:
                if bc == rk_c:
                    blockers = sum(1 for rr in range(br + 1, rk_r) if b[rr * COLS + rk_c])
                    if blockers <= 1:
                        phi[POS_OFFSET + 8] += 1.0
        if board.black_king >= 0:
            bk_r, bk_c = divmod(board.black_king, COLS)
            for rr, rc in red_rooks + red_cannons:
                if rc == bk_c:
                    blockers = sum(1 for r0 in range(bk_r + 1, rr) if b[r0 * COLS + bk_c])
                    if blockers <= 1:
                        phi[POS_OFFSET + 8] -= 1.0

        # 10: Cannon battery (2 cannons on same col or row)
        if len(red_cannons) == 2 and (red_cannons[0][0] == red_cannons[1][0] or red_cannons[0][1] == red_cannons[1][1]):
            phi[POS_OFFSET + 10] += 1.0
        if len(black_cannons) == 2 and (black_cannons[0][0] == black_cannons[1][0] or black_cannons[0][1] == black_cannons[1][1]):
            phi[POS_OFFSET + 10] -= 1.0

        # 11: Endgame pawn advance
        if red_non_pawn_mat + black_non_pawn_mat <= 6:
            for sq in range(BOARD_SIZE):
                p = b[sq]
                if p == "P":
                    r, _ = divmod(sq, COLS)
                    if r <= 4:
                        phi[POS_OFFSET + 11] += (5 - r) * 0.35
                elif p == "p":
                    r, _ = divmod(sq, COLS)
                    if r >= 5:
                        phi[POS_OFFSET + 11] -= (r - 4) * 0.35

        return phi

    @staticmethod
    def evaluate_red_fast(board: XiangqiBoard, w: List[float]) -> int:
        """Fast pure-Python evaluation from Red's perspective in centipawns."""
        score = w[POS_OFFSET + 0] if board.turn == RED else -w[POS_OFFSET + 0]
        b = board.board

        red_pawn_files = [0] * COLS
        black_pawn_files = [0] * COLS
        red_rooks_c: List[int] = []
        black_rooks_c: List[int] = []
        red_cannons: List[Tuple[int, int]] = []
        black_cannons: List[Tuple[int, int]] = []
        red_advisors = 0
        black_advisors = 0
        red_elephants = 0
        black_elephants = 0
        non_pawn_pieces = 0
        red_endgame_pawn = 0.0
        black_endgame_pawn = 0.0

        w_crossed = w[POS_OFFSET + 4]
        w_conn = w[POS_OFFSET + 5]
        w_cc = w[POS_OFFSET + 3]
        w_hc = w[POS_OFFSET + 9]

        for sq in range(BOARD_SIZE):
            p = b[sq]
            if not p:
                continue
            r, c = divmod(sq, COLS)
            c5 = c if c <= 4 else 8 - c

            if p.isupper():
                if p == "P":
                    score += w[5] + w[PST_OFFSET + 300 + r * 5 + c5]
                    red_pawn_files[c] += 1
                    if r <= 4:
                        score += w_crossed
                        red_endgame_pawn += (5 - r) * 0.35
                        if (c > 0 and b[sq - 1] == "P") or (c < 8 and b[sq + 1] == "P"):
                            score += w_conn
                elif p == "R":
                    score += w[3] + w[PST_OFFSET + 200 + r * 5 + c5]
                    red_rooks_c.append(c)
                    non_pawn_pieces += 1
                elif p == "C":
                    score += w[4] + w[PST_OFFSET + 250 + r * 5 + c5]
                    red_cannons.append((r, c))
                    non_pawn_pieces += 1
                    if c == 4:
                        score += w_cc
                elif p == "H":
                    score += w[2] + w[PST_OFFSET + 150 + r * 5 + c5]
                    non_pawn_pieces += 1
                    if 2 <= c <= 6 and 2 <= r <= 7:
                        score += w_hc
                elif p == "A":
                    score += w[0] + w[PST_OFFSET + 50 + r * 5 + c5]
                    red_advisors += 1
                elif p == "E":
                    score += w[1] + w[PST_OFFSET + 100 + r * 5 + c5]
                    red_elephants += 1
                elif p == "K":
                    score += w[PST_OFFSET + r * 5 + c5]
            else:
                mr = 9 - r
                if p == "p":
                    score -= w[5] + w[PST_OFFSET + 300 + mr * 5 + c5]
                    black_pawn_files[c] += 1
                    if r >= 5:
                        score -= w_crossed
                        black_endgame_pawn += (r - 4) * 0.35
                        if (c > 0 and b[sq - 1] == "p") or (c < 8 and b[sq + 1] == "p"):
                            score -= w_conn
                elif p == "r":
                    score -= w[3] + w[PST_OFFSET + 200 + mr * 5 + c5]
                    black_rooks_c.append(c)
                    non_pawn_pieces += 1
                elif p == "c":
                    score -= w[4] + w[PST_OFFSET + 250 + mr * 5 + c5]
                    black_cannons.append((r, c))
                    non_pawn_pieces += 1
                    if c == 4:
                        score -= w_cc
                elif p == "h":
                    score -= w[2] + w[PST_OFFSET + 150 + mr * 5 + c5]
                    non_pawn_pieces += 1
                    if 2 <= c <= 6 and 2 <= r <= 7:
                        score -= w_hc
                elif p == "a":
                    score -= w[0] + w[PST_OFFSET + 50 + mr * 5 + c5]
                    black_advisors += 1
                elif p == "e":
                    score -= w[1] + w[PST_OFFSET + 100 + mr * 5 + c5]
                    black_elephants += 1
                elif p == "k":
                    score -= w[PST_OFFSET + mr * 5 + c5]

        w_open = w[POS_OFFSET + 1]
        w_semi = w[POS_OFFSET + 2]
        for c in red_rooks_c:
            if red_pawn_files[c] == 0:
                score += w_open if black_pawn_files[c] == 0 else w_semi
        for c in black_rooks_c:
            if black_pawn_files[c] == 0:
                score -= w_open if red_pawn_files[c] == 0 else w_semi

        if red_advisors == 2:
            score += w[POS_OFFSET + 6]
        if black_advisors == 2:
            score -= w[POS_OFFSET + 6]
        if red_elephants == 2:
            score += w[POS_OFFSET + 7]
        if black_elephants == 2:
            score -= w[POS_OFFSET + 7]

        # 8: Exposed king file pressure
        w_exp = w[POS_OFFSET + 8]
        if w_exp != 0.0:
            if board.red_king >= 0:
                rk_r, rk_c = divmod(board.red_king, COLS)
                for sq_r in range(0, rk_r):
                    ep = b[sq_r * COLS + rk_c]
                    if ep == "r" or ep == "c":
                        blockers = 0
                        for rr in range(sq_r + 1, rk_r):
                            if b[rr * COLS + rk_c]:
                                blockers += 1
                                if blockers > 1:
                                    break
                        if blockers <= 1:
                            score += w_exp
            if board.black_king >= 0:
                bk_r, bk_c = divmod(board.black_king, COLS)
                for sq_r in range(bk_r + 1, ROWS):
                    ep = b[sq_r * COLS + bk_c]
                    if ep == "R" or ep == "C":
                        blockers = 0
                        for rr in range(bk_r + 1, sq_r):
                            if b[rr * COLS + bk_c]:
                                blockers += 1
                                if blockers > 1:
                                    break
                        if blockers <= 1:
                            score -= w_exp

        if len(red_cannons) == 2 and (red_cannons[0][0] == red_cannons[1][0] or red_cannons[0][1] == red_cannons[1][1]):
            score += w[POS_OFFSET + 10]
        if len(black_cannons) == 2 and (black_cannons[0][0] == black_cannons[1][0] or black_cannons[0][1] == black_cannons[1][1]):
            score -= w[POS_OFFSET + 10]

        if non_pawn_pieces <= 6:
            score += w[POS_OFFSET + 11] * (red_endgame_pawn - black_endgame_pawn)

        return int(score)

    def td_leaf_update(
        self,
        leaf_features: List[np.ndarray],
        leaf_scores_cp: List[float],
        outcome_red: float,
        lr: float = 0.35,
        lam: float = 0.7,
    ) -> float:
        """
        Update evaluation weights via TD-Leaf(lambda).
        Returns mean absolute TD error for monitoring learning progress.
        """
        n = len(leaf_features)
        if n == 0:
            return 0.0

        r_vals = [math.tanh(s / EVAL_SCALE) for s in leaf_scores_cp]
        r_vals.append(float(outcome_red))

        # Temporal differences d_t = r_{t+1} - r_t
        deltas = [r_vals[t + 1] - r_vals[t] for t in range(n)]

        # Backward eligibility accumulation: err_t = sum_{j>=t} lam^(j-t) * delta_j
        errors = [0.0] * n
        acc = 0.0
        for t in range(n - 1, -1, -1):
            acc = deltas[t] + lam * acc
            errors[t] = acc

        grad = np.zeros(TOTAL_FEATURES, dtype=np.float64)
        for t in range(n):
            rt = r_vals[t]
            deriv = (1.0 - rt * rt)
            grad += errors[t] * deriv * leaf_features[t]

        grad /= max(1, n)

        with self.lock:
            w_arr = np.array(self.weights, dtype=np.float64)
            # Mild L2 regularization on PST and positional weights toward baseline to prevent drift
            base_arr = np.array(self.baseline_weights, dtype=np.float64)
            reg = 0.002 * (w_arr - base_arr)
            w_arr = w_arr + lr * grad - reg

            # Clamp material weights to keep Xiangqi piece hierarchy sane while still allowing adaptation
            bounds = [
                (100.0, 320.0),   # A
                (100.0, 320.0),   # E
                (260.0, 620.0),   # H
                (650.0, 1250.0),  # R
                (300.0, 680.0),   # C
                (55.0, 220.0),    # P
            ]
            for i, (lo, hi) in enumerate(bounds):
                w_arr[i] = float(np.clip(w_arr[i], lo, hi))

            # Clamp PSTs to [-120, +160]
            w_arr[PST_OFFSET:POS_OFFSET] = np.clip(w_arr[PST_OFFSET:POS_OFFSET], -120.0, 160.0)
            # Clamp positional weights to [-100, +100]
            w_arr[POS_OFFSET:] = np.clip(w_arr[POS_OFFSET:], -100.0, 100.0)

            self.weights = w_arr.tolist()
            self.learning_updates += 1

        return float(np.mean(np.abs(errors)))

    def record_opening_experience(
        self,
        moves_taken: List[Tuple[int, str]],
        outcome_red: float,
        max_plies: int = 16,
    ) -> None:
        """
        Record (zobrist, uci_move) pairs from the first `max_plies` moves of a game
        into the opening experience book.
        """
        with self.lock:
            for z_hash, uci in moves_taken[:max_plies]:
                key = str(z_hash)
                bucket = self.opening_book.setdefault(key, {})
                entry = bucket.get(uci)
                if entry is None:
                    bucket[uci] = [1, float(outcome_red)]
                else:
                    entry[0] += 1
                    entry[1] += float(outcome_red)

            # Cap opening book size to prevent unbounded JSON growth
            if len(self.opening_book) > 4500:
                # Prune least-visited entries
                sorted_keys = sorted(
                    self.opening_book.keys(),
                    key=lambda k: sum(v[0] for v in self.opening_book[k].values()),
                )
                for k in sorted_keys[: len(self.opening_book) - 4000]:
                    del self.opening_book[k]

    def query_opening_book(
        self,
        zobrist: int,
        side: int,
        legal_ucis: Optional[set] = None,
        min_visits: int = 3,
    ) -> Optional[str]:
        """Pick a proven strong move from the learned opening experience book if confident."""
        with self.lock:
            bucket = self.opening_book.get(str(zobrist))
            if not bucket:
                return None

            best_uci = None
            best_score = -999.0
            total_visits = sum(v[0] for v in bucket.values())
            if total_visits < min_visits:
                return None

            for uci, (visits, red_sum) in bucket.items():
                if legal_ucis is not None and uci not in legal_ucis:
                    continue
                if visits < 2:
                    continue
                # Win rate from `side`'s perspective: (side * red_sum / visits)
                avg_val = (side * red_sum) / visits
                # Require positive or near-even learned score plus visit confidence
                confidence = min(1.0, visits / 8.0)
                score = avg_val * confidence + 0.02 * math.log(visits + 1)
                if avg_val > -0.05 and score > best_score:
                    best_score = score
                    best_uci = uci

            return best_uci

    def get_summary(self) -> Dict:
        with self.lock:
            level, title, floor_xp, next_xp = compute_level(self.xp)
            w = self.weights
            material = {
                "Sĩ": round(w[0], 1),
                "Tượng": round(w[1], 1),
                "Mã": round(w[2], 1),
                "Xe": round(w[3], 1),
                "Pháo": round(w[4], 1),
                "Tốt": round(w[5], 1),
            }
            positional = [
                {"name": POS_FEATURE_NAMES[i], "value": round(w[POS_OFFSET + i], 1)}
                for i in range(NUM_POS)
            ]
            # Extract symmetric 10x9 PST heatmaps for key pieces (R, C, H, P)
            pst_maps = {}
            for key, label in (("R", "Xe"), ("C", "Pháo"), ("H", "Mã"), ("P", "Tốt")):
                idx = PIECE_TO_IDX[key]
                grid = []
                for r in range(ROWS):
                    row = []
                    for c in range(COLS):
                        c5 = c if c <= 4 else 8 - c
                        row.append(round(w[PST_OFFSET + idx * 50 + r * 5 + c5], 1))
                    grid.append(row)
                pst_maps[key] = {"label": label, "grid": grid}

            return {
                "level": level,
                "title": title,
                "xp": self.xp,
                "floor_xp": floor_xp,
                "next_xp": next_xp,
                "elo": round(self.elo, 1),
                "self_play_games": self.self_play_games,
                "human_games": self.human_games,
                "human_wins": self.human_wins,
                "human_losses": self.human_losses,
                "human_draws": self.human_draws,
                "self_red_wins": self.self_red_wins,
                "self_black_wins": self.self_black_wins,
                "self_draws": self.self_draws,
                "learning_updates": self.learning_updates,
                "opening_positions": len(self.opening_book),
                "material_weights": material,
                "positional_weights": positional,
                "pst_maps": pst_maps,
                "elo_history": self.elo_history[-80:],
            }
