"""Alpha-Beta search engine with TT, Quiescence, Killers, History, and PV leaf extraction."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .brain import BotBrain
from .engine import BOARD_SIZE, RED, XiangqiBoard, move_to_uci, uci_to_move

MATE_SCORE = 30000
INF = 50000

PIECE_CAPTURE_VAL = {
    "K": 10000, "k": 10000,
    "R": 900, "r": 900,
    "C": 450, "c": 450,
    "H": 400, "h": 400,
    "E": 200, "e": 200,
    "A": 200, "a": 200,
    "P": 100, "p": 100,
}

# TT flags
TT_EXACT = 0
TT_LOWER = 1
TT_UPPER = 2


class SearchTimeout(Exception):
    pass


@dataclass
class SearchResult:
    move: Optional[Tuple[int, int]]
    score_cp: int          # Score from side-to-move perspective
    score_red_cp: int      # Score from Red perspective
    depth: int
    nodes: int
    elapsed_ms: int
    pv: List[Tuple[int, int]]
    leaf_features: Optional[np.ndarray]
    leaf_score_red: float
    from_book: bool = False


class XiangqiAI:
    """Search engine parameterized by a BotBrain's learned weights."""

    def __init__(self, brain: Optional[BotBrain] = None) -> None:
        self.brain = brain
        self.tt: Dict[int, Tuple[int, int, int, Optional[Tuple[int, int]]]] = {}
        self.killers: List[List[Optional[Tuple[int, int]]]] = []
        self.history: Dict[Tuple[int, int], int] = {}
        self.nodes: int = 0
        self.deadline: float = 0.0
        self.weights: List[float] = []

    def _check_time(self) -> None:
        if (self.nodes & 511) == 0 and self.deadline > 0 and time.perf_counter() >= self.deadline:
            raise SearchTimeout()

    def _score_move(
        self,
        board: XiangqiBoard,
        move: Tuple[int, int],
        tt_move: Optional[Tuple[int, int]],
        ply: int,
    ) -> int:
        if move == tt_move:
            return 10_000_000
        captured = board.board[move[1]]
        if captured:
            attacker = board.board[move[0]]
            # MVV-LVA
            return 1_000_000 + PIECE_CAPTURE_VAL.get(captured, 0) * 16 - PIECE_CAPTURE_VAL.get(attacker, 0)
        if ply < len(self.killers):
            k = self.killers[ply]
            if move == k[0]:
                return 500_000
            if move == k[1]:
                return 400_000
        return self.history.get(move, 0)

    def _quiescence(
        self,
        board: XiangqiBoard,
        alpha: int,
        beta: int,
        ply: int,
        q_ply: int,
    ) -> Tuple[int, List[Tuple[int, int]]]:
        self.nodes += 1
        self._check_time()

        us = board.turn
        if board.is_repetition_draw(threshold=3):
            return 0, []

        in_check = board.is_in_check(us)
        stand_pat = BotBrain.evaluate_red_fast(board, self.weights) * us

        if not in_check:
            if stand_pat >= beta:
                return beta, []
            if stand_pat > alpha:
                alpha = stand_pat
            if q_ply >= 4:
                return alpha, []
        elif q_ply >= 4:
            return stand_pat, []

        moves = board.generate_pseudo_legal_moves(us, captures_only=not in_check)
        moves.sort(key=lambda m: self._score_move(board, m, None, ply), reverse=True)

        best_pv: List[Tuple[int, int]] = []
        legal_count = 0
        for m in moves:
            board.make_move(m)
            if board.is_in_check(us):
                board.undo_move()
                continue
            legal_count += 1
            score, child_pv = self._quiescence(board, -beta, -alpha, ply + 1, q_ply + 1)
            score = -score
            board.undo_move()

            if score >= beta:
                return beta, []
            if score > alpha:
                alpha = score
                best_pv = [m] + child_pv

        if in_check and legal_count == 0:
            return -MATE_SCORE + ply, []

        return alpha, best_pv

    def _negamax(
        self,
        board: XiangqiBoard,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
        allow_null: bool = True,
    ) -> Tuple[int, List[Tuple[int, int]]]:
        self.nodes += 1
        self._check_time()

        if ply > 0 and board.is_repetition_draw(threshold=3):
            return 0, []
        if board.is_fifty_move_draw():
            return 0, []

        us = board.turn
        in_check = board.is_in_check(us)
        if in_check and ply < 8:
            depth += 1  # Check extension

        if depth <= 0:
            return self._quiescence(board, alpha, beta, ply, 0)

        z = board.zobrist
        tt_entry = self.tt.get(z)
        tt_move: Optional[Tuple[int, int]] = None
        if tt_entry is not None:
            t_depth, t_flag, t_score, t_move = tt_entry
            tt_move = t_move
            if t_depth >= depth and ply > 0:
                if t_flag == TT_EXACT:
                    return t_score, [t_move] if t_move else []
                elif t_flag == TT_LOWER and t_score >= beta:
                    return t_score, [t_move] if t_move else []
                elif t_flag == TT_UPPER and t_score <= alpha:
                    return t_score, [t_move] if t_move else []

        # Null-move pruning (skip if in check or near root or low depth)
        if allow_null and not in_check and depth >= 3 and ply > 0:
            prev_z = board.make_null_move()
            null_score, _ = self._negamax(board, depth - 3, -beta, -beta + 1, ply + 1, allow_null=False)
            null_score = -null_score
            board.undo_null_move(prev_z)
            if null_score >= beta:
                return beta, []

        moves = board.generate_pseudo_legal_moves(us, captures_only=False)
        moves.sort(key=lambda m: self._score_move(board, m, tt_move, ply), reverse=True)

        orig_alpha = alpha
        best_score = -INF
        best_move: Optional[Tuple[int, int]] = None
        best_pv: List[Tuple[int, int]] = []
        legal_count = 0

        for m in moves:
            board.make_move(m)
            if board.is_in_check(us):
                board.undo_move()
                continue
            legal_count += 1

            # Late Move Reduction for quiet moves late in the list
            if legal_count >= 6 and depth >= 3 and not in_check and not board.board[m[1]] and m != tt_move:
                score, child_pv = self._negamax(board, depth - 2, -alpha - 1, -alpha, ply + 1, allow_null=True)
                score = -score
                if score > alpha:
                    score, child_pv = self._negamax(board, depth - 1, -beta, -alpha, ply + 1, allow_null=True)
                    score = -score
            else:
                score, child_pv = self._negamax(board, depth - 1, -beta, -alpha, ply + 1, allow_null=True)
                score = -score

            board.undo_move()

            if score > best_score:
                best_score = score
                best_move = m
                best_pv = [m] + child_pv

            if score > alpha:
                alpha = score

            if alpha >= beta:
                # Killer & History update for quiet moves
                if not board.board[m[1]]:
                    if ply < len(self.killers) and self.killers[ply][0] != m:
                        self.killers[ply][1] = self.killers[ply][0]
                        self.killers[ply][0] = m
                    self.history[m] = self.history.get(m, 0) + depth * depth
                break

        if legal_count == 0:
            return -MATE_SCORE + ply, []

        if best_move is not None:
            flag = TT_EXACT
            if best_score <= orig_alpha:
                flag = TT_UPPER
            elif best_score >= beta:
                flag = TT_LOWER
            if len(self.tt) > 150_000:
                self.tt.clear()
            self.tt[z] = (depth, flag, best_score, best_move)

        return best_score, best_pv

    def search(
        self,
        board: XiangqiBoard,
        max_depth: int = 3,
        time_limit_sec: float = 1.5,
        weights: Optional[List[float]] = None,
        use_book: bool = True,
        explore_temp: float = 0.0,
    ) -> SearchResult:
        """
        Iterative deepening search.
        If `explore_temp > 0`, samples among top root moves for self-play diversity.
        """
        start = time.perf_counter()
        if weights is not None:
            self.weights = list(weights)
        elif self.brain is not None:
            with self.brain.lock:
                self.weights = list(self.brain.weights)
        else:
            raise ValueError("Either brain or explicit weights must be provided")

        legal_moves = board.generate_legal_moves()
        if not legal_moves:
            return SearchResult(
                move=None,
                score_cp=-MATE_SCORE,
                score_red_cp=-MATE_SCORE * board.turn,
                depth=0,
                nodes=0,
                elapsed_ms=0,
                pv=[],
                leaf_features=None,
                leaf_score_red=0.0,
            )

        # Check learned opening book (when not exploring randomly)
        if use_book and self.brain is not None and explore_temp <= 0.0 and len(board.undo_stack) < 16:
            legal_ucis = {move_to_uci(m) for m in legal_moves}
            book_uci = self.brain.query_opening_book(board.zobrist, board.turn, legal_ucis=legal_ucis)
            if book_uci is not None:
                bm = uci_to_move(book_uci)
                board.make_move(bm)
                phi = BotBrain.extract_features(board)
                red_sc = float(BotBrain.evaluate_red_fast(board, self.weights))
                board.undo_move()
                elapsed_ms = int((time.perf_counter() - start) * 1000)
                return SearchResult(
                    move=bm,
                    score_cp=int(red_sc * board.turn),
                    score_red_cp=int(red_sc),
                    depth=max_depth,
                    nodes=1,
                    elapsed_ms=elapsed_ms,
                    pv=[bm],
                    leaf_features=phi,
                    leaf_score_red=red_sc,
                    from_book=True,
                )

        self.nodes = 0
        self.killers = [[None, None] for _ in range(32)]
        if len(self.history) > 10000:
            self.history.clear()

        # Soft deadline only after depth 1 finishes
        self.deadline = 0.0
        best_move = legal_moves[0]
        best_score = 0
        best_pv: List[Tuple[int, int]] = [best_move]
        completed_depth = 0

        # If exploring at root, score root moves at shallow depth and sample
        if explore_temp > 0.0 and len(legal_moves) > 1:
            root_scores: List[Tuple[Tuple[int, int], int, List[Tuple[int, int]]]] = []
            d = max(1, max_depth)
            for m in legal_moves:
                board.make_move(m)
                sc, pv = self._negamax(board, d - 1, -INF, INF, 1, allow_null=True)
                sc = -sc
                board.undo_move()
                root_scores.append((m, sc, [m] + pv))
            root_scores.sort(key=lambda x: x[1], reverse=True)
            top = root_scores[: min(5, len(root_scores))]
            max_s = top[0][1]
            # Softmax over centipawns scaled by explore_temp
            probs = [math.exp(max(-20.0, (item[1] - max_s) / max(1.0, explore_temp))) for item in top]
            chosen = random.choices(top, weights=probs, k=1)[0]
            best_move, best_score, best_pv = chosen
            completed_depth = d
        else:
            for d in range(1, max_depth + 1):
                if d >= 2 and time_limit_sec > 0:
                    self.deadline = start + time_limit_sec
                try:
                    sc, pv = self._negamax(board, d, -INF, INF, 0, allow_null=True)
                    if pv:
                        best_move = pv[0]
                        best_score = sc
                        best_pv = pv
                    completed_depth = d
                    if abs(best_score) >= MATE_SCORE - 50:
                        break
                except SearchTimeout:
                    break
                if time_limit_sec > 0 and (time.perf_counter() - start) >= time_limit_sec * 0.65:
                    break

        # Extract exact PV leaf features for TD-Leaf(lambda) learning
        applied = 0
        for pm in best_pv:
            if pm in board.generate_legal_moves():
                board.make_move(pm)
                applied += 1
            else:
                break
        leaf_features = BotBrain.extract_features(board)
        leaf_score_red = float(BotBrain.evaluate_red_fast(board, self.weights))
        for _ in range(applied):
            board.undo_move()

        elapsed_ms = int((time.perf_counter() - start) * 1000)
        return SearchResult(
            move=best_move,
            score_cp=best_score,
            score_red_cp=best_score * board.turn,
            depth=completed_depth,
            nodes=self.nodes,
            elapsed_ms=elapsed_ms,
            pv=best_pv,
            leaf_features=leaf_features,
            leaf_score_red=leaf_score_red,
            from_book=False,
        )
