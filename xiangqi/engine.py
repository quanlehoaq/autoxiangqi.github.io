"""Core Xiangqi (Cờ Tướng) rules engine with fast move generation and Zobrist hashing."""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

RED = 1
BLACK = -1

ROWS = 10
COLS = 9
BOARD_SIZE = 90

# Initial board layout (row 0 = Black top, row 9 = Red bottom)
START_FEN = "rheakaehr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RHEAKAEHR r - - 0 1"

PIECE_NAMES_VI = {
    "K": "Tướng", "k": "Tướng",
    "A": "Sĩ", "a": "Sĩ",
    "E": "Tượng", "e": "Tượng",
    "H": "Mã", "h": "Mã",
    "R": "Xe", "r": "Xe",
    "C": "Pháo", "c": "Pháo",
    "P": "Tốt", "p": "Tốt",
}

PIECE_HANZI = {
    "K": "帥", "k": "將",
    "A": "仕", "a": "士",
    "E": "相", "e": "象",
    "H": "傌", "h": "馬",
    "R": "俥", "r": "車",
    "C": "炮", "c": "砲",
    "P": "兵", "p": "卒",
}

ALL_PIECES = "KAEHRCPkaehrcp"

# Precompute Zobrist table deterministically so opening book hashes persist across sessions
_rng = random.Random(20261203)
ZOBRIST_PIECE: Dict[str, List[int]] = {
    p: [_rng.getrandbits(64) for _ in range(BOARD_SIZE)] for p in ALL_PIECES
}
ZOBRIST_SIDE: int = _rng.getrandbits(64)

# Horse move deltas: (dr, dc, leg_dr, leg_dc)
HORSE_MOVES = (
    (-2, -1, -1, 0), (-2, 1, -1, 0),
    (2, -1, 1, 0), (2, 1, 1, 0),
    (-1, -2, 0, -1), (1, -2, 0, -1),
    (-1, 2, 0, 1), (1, 2, 0, 1),
)

# For reverse check detection: from king_sq, if enemy horse is at (kr+dr, kc+dc),
# the horse's leg relative to king is at (kr + leg_dr_from_king, kc + leg_dc_from_king)
HORSE_ATTACK_CHECK = (
    (-2, -1, -1, -1), (-2, 1, -1, 1),
    (2, -1, 1, -1), (2, 1, 1, 1),
    (-1, -2, -1, -1), (1, -2, 1, -1),
    (-1, 2, -1, 1), (1, 2, 1, 1),
)

ELEPHANT_MOVES = (
    (-2, -2, -1, -1), (-2, 2, -1, 1),
    (2, -2, 1, -1), (2, 2, 1, 1),
)

ADVISOR_MOVES = ((-1, -1), (-1, 1), (1, -1), (1, 1))
ORTHO_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def piece_color(piece: str) -> int:
    if not piece:
        return 0
    return RED if piece.isupper() else BLACK


def sq_to_rc(sq: int) -> Tuple[int, int]:
    return divmod(sq, COLS)


def rc_to_sq(r: int, c: int) -> int:
    return r * COLS + c


def sq_to_uci(sq: int) -> str:
    r, c = divmod(sq, COLS)
    return f"{chr(ord('a') + c)}{9 - r}"


def uci_to_sq(s: str) -> int:
    c = ord(s[0]) - ord("a")
    r = 9 - int(s[1])
    return r * COLS + c


def move_to_uci(move: Tuple[int, int]) -> str:
    return sq_to_uci(move[0]) + sq_to_uci(move[1])


def uci_to_move(uci: str) -> Tuple[int, int]:
    return (uci_to_sq(uci[:2]), uci_to_sq(uci[2:4]))


def in_palace(r: int, c: int, color: int) -> bool:
    if c < 3 or c > 5:
        return False
    return (7 <= r <= 9) if color == RED else (0 <= r <= 2)


class XiangqiBoard:
    """Fast Xiangqi board state supporting make/undo, legal move generation, and notation."""

    def __init__(self, fen: str = START_FEN) -> None:
        self.board: List[str] = [""] * BOARD_SIZE
        self.turn: int = RED
        self.halfmove_clock: int = 0
        self.fullmove_number: int = 1
        self.red_king: int = -1
        self.black_king: int = -1
        self.zobrist: int = 0
        self.undo_stack: List[Tuple[int, int, str, int, int, int, int]] = []
        self.hash_history: List[int] = []
        self.hash_counts: Dict[int, int] = {}
        self.load_fen(fen)

    def load_fen(self, fen: str) -> None:
        parts = fen.strip().split()
        rows_str = parts[0].split("/")
        if len(rows_str) != ROWS:
            raise ValueError(f"Invalid Xiangqi FEN rows: {fen}")

        self.board = [""] * BOARD_SIZE
        self.red_king = -1
        self.black_king = -1
        self.zobrist = 0

        fen_alias = {"N": "H", "n": "h", "B": "E", "b": "e"}

        for r, row_str in enumerate(rows_str):
            c = 0
            for ch in row_str:
                if ch.isdigit():
                    c += int(ch)
                else:
                    p = fen_alias.get(ch, ch)
                    if p not in ALL_PIECES:
                        raise ValueError(f"Invalid piece '{ch}' in FEN")
                    sq = r * COLS + c
                    self.board[sq] = p
                    self.zobrist ^= ZOBRIST_PIECE[p][sq]
                    if p == "K":
                        self.red_king = sq
                    elif p == "k":
                        self.black_king = sq
                    c += 1
            if c != COLS:
                raise ValueError(f"Invalid column count in FEN row {r}: {row_str}")

        side = parts[1].lower() if len(parts) > 1 else "r"
        self.turn = RED if side in ("r", "w") else BLACK
        if self.turn == BLACK:
            self.zobrist ^= ZOBRIST_SIDE

        self.halfmove_clock = int(parts[4]) if len(parts) > 4 and parts[4].isdigit() else 0
        self.fullmove_number = int(parts[5]) if len(parts) > 5 and parts[5].isdigit() else 1

        self.undo_stack.clear()
        self.hash_history = [self.zobrist]
        self.hash_counts = {self.zobrist: 1}

    def to_fen(self) -> str:
        rows = []
        for r in range(ROWS):
            empty = 0
            row_chars = []
            for c in range(COLS):
                p = self.board[r * COLS + c]
                if not p:
                    empty += 1
                else:
                    if empty:
                        row_chars.append(str(empty))
                        empty = 0
                    row_chars.append(p)
            if empty:
                row_chars.append(str(empty))
            rows.append("".join(row_chars))
        side = "r" if self.turn == RED else "b"
        return f"{'/'.join(rows)} {side} - - {self.halfmove_clock} {self.fullmove_number}"

    def clone(self) -> "XiangqiBoard":
        b = XiangqiBoard.__new__(XiangqiBoard)
        b.board = self.board.copy()
        b.turn = self.turn
        b.halfmove_clock = self.halfmove_clock
        b.fullmove_number = self.fullmove_number
        b.red_king = self.red_king
        b.black_king = self.black_king
        b.zobrist = self.zobrist
        b.undo_stack = self.undo_stack.copy()
        b.hash_history = self.hash_history.copy()
        b.hash_counts = self.hash_counts.copy()
        return b

    def make_move(self, move: Tuple[int, int]) -> None:
        from_sq, to_sq = move
        piece = self.board[from_sq]
        captured = self.board[to_sq]

        self.undo_stack.append((
            from_sq,
            to_sq,
            captured,
            self.zobrist,
            self.halfmove_clock,
            self.red_king,
            self.black_king,
        ))

        self.zobrist ^= ZOBRIST_PIECE[piece][from_sq]
        if captured:
            self.zobrist ^= ZOBRIST_PIECE[captured][to_sq]
            self.halfmove_clock = 0
        else:
            self.halfmove_clock += 1

        self.board[to_sq] = piece
        self.board[from_sq] = ""
        self.zobrist ^= ZOBRIST_PIECE[piece][to_sq]

        if piece == "K":
            self.red_king = to_sq
        elif piece == "k":
            self.black_king = to_sq

        if self.turn == BLACK:
            self.fullmove_number += 1
        self.turn = -self.turn
        self.zobrist ^= ZOBRIST_SIDE

        self.hash_history.append(self.zobrist)
        self.hash_counts[self.zobrist] = self.hash_counts.get(self.zobrist, 0) + 1

    def undo_move(self) -> None:
        if not self.undo_stack:
            return
        cur_hash = self.hash_history.pop()
        cnt = self.hash_counts.get(cur_hash, 1) - 1
        if cnt <= 0:
            self.hash_counts.pop(cur_hash, None)
        else:
            self.hash_counts[cur_hash] = cnt

        from_sq, to_sq, captured, prev_zobrist, prev_hm, prev_rk, prev_bk = self.undo_stack.pop()
        piece = self.board[to_sq]
        self.board[from_sq] = piece
        self.board[to_sq] = captured
        self.zobrist = prev_zobrist
        self.halfmove_clock = prev_hm
        self.red_king = prev_rk
        self.black_king = prev_bk

        self.turn = -self.turn
        if self.turn == BLACK:
            self.fullmove_number -= 1

    def make_null_move(self) -> int:
        prev_z = self.zobrist
        self.turn = -self.turn
        self.zobrist ^= ZOBRIST_SIDE
        return prev_z

    def undo_null_move(self, prev_z: int) -> None:
        self.turn = -self.turn
        self.zobrist = prev_z

    def kings_facing(self) -> bool:
        if self.red_king < 0 or self.black_king < 0:
            return False
        rk_r, rk_c = divmod(self.red_king, COLS)
        bk_r, bk_c = divmod(self.black_king, COLS)
        if rk_c != bk_c:
            return False
        for r in range(bk_r + 1, rk_r):
            if self.board[r * COLS + rk_c]:
                return False
        return True

    def is_in_check(self, color: int) -> bool:
        king_sq = self.red_king if color == RED else self.black_king
        if king_sq < 0:
            return True
        kr, kc = divmod(king_sq, COLS)

        enemy_rook = "r" if color == RED else "R"
        enemy_cannon = "c" if color == RED else "C"
        enemy_king = "k" if color == RED else "K"
        enemy_horse = "h" if color == RED else "H"
        enemy_pawn = "p" if color == RED else "P"

        # 1. Orthogonal rays: Rook, Flying King, Cannon, and Pawn
        for dr, dc in ORTHO_DIRS:
            r, c = kr + dr, kc + dc
            screen_seen = False
            dist = 1
            while 0 <= r < ROWS and 0 <= c < COLS:
                p = self.board[r * COLS + c]
                if p:
                    if not screen_seen:
                        if p == enemy_rook or p == enemy_king:
                            return True
                        if dist == 1 and p == enemy_pawn:
                            # Enemy pawn attacks king if pawn is facing king's direction or sideways
                            if color == RED:
                                # Black pawn moves down (+1 row) or sideways (dr==0)
                                if dr == -1 or dr == 0:
                                    return True
                            else:
                                # Red pawn moves up (-1 row) or sideways (dr==0)
                                if dr == 1 or dr == 0:
                                    return True
                        screen_seen = True
                    else:
                        if p == enemy_cannon:
                            return True
                        break
                r += dr
                c += dc
                dist += 1

        # 2. Horse attacks (blocking leg is orthogonal neighbor of the HORSE)
        for dr, dc, leg_dr, leg_dc in HORSE_ATTACK_CHECK:
            hr, hc = kr + dr, kc + dc
            if 0 <= hr < ROWS and 0 <= hc < COLS:
                if self.board[hr * COLS + hc] == enemy_horse:
                    lr, lc = kr + leg_dr, kc + leg_dc
                    if not self.board[lr * COLS + lc]:
                        return True

        return False

    def generate_pseudo_legal_moves(self, color: int, captures_only: bool = False) -> List[Tuple[int, int]]:
        moves: List[Tuple[int, int]] = []
        board = self.board
        is_red = color == RED

        for sq in range(BOARD_SIZE):
            p = board[sq]
            if not p:
                continue
            if (p.isupper()) != is_red:
                continue

            r, c = divmod(sq, COLS)
            pt = p.upper()

            if pt == "R":
                for dr, dc in ORTHO_DIRS:
                    nr, nc = r + dr, c + dc
                    while 0 <= nr < ROWS and 0 <= nc < COLS:
                        nsq = nr * COLS + nc
                        tp = board[nsq]
                        if not tp:
                            if not captures_only:
                                moves.append((sq, nsq))
                        else:
                            if (tp.isupper()) != is_red:
                                moves.append((sq, nsq))
                            break
                        nr += dr
                        nc += dc

            elif pt == "C":
                for dr, dc in ORTHO_DIRS:
                    nr, nc = r + dr, c + dc
                    jumped = False
                    while 0 <= nr < ROWS and 0 <= nc < COLS:
                        nsq = nr * COLS + nc
                        tp = board[nsq]
                        if not jumped:
                            if not tp:
                                if not captures_only:
                                    moves.append((sq, nsq))
                            else:
                                jumped = True
                        else:
                            if tp:
                                if (tp.isupper()) != is_red:
                                    moves.append((sq, nsq))
                                break
                        nr += dr
                        nc += dc

            elif pt == "H":
                for dr, dc, ldr, ldc in HORSE_MOVES:
                    lr, lc = r + ldr, c + ldc
                    if 0 <= lr < ROWS and 0 <= lc < COLS and not board[lr * COLS + lc]:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < ROWS and 0 <= nc < COLS:
                            nsq = nr * COLS + nc
                            tp = board[nsq]
                            if tp:
                                if (tp.isupper()) != is_red:
                                    moves.append((sq, nsq))
                            elif not captures_only:
                                moves.append((sq, nsq))

            elif pt == "E":
                for dr, dc, er, ec in ELEPHANT_MOVES:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < ROWS and 0 <= nc < COLS:
                        # Cannot cross river
                        if is_red and nr < 5:
                            continue
                        if not is_red and nr > 4:
                            continue
                        if not board[(r + er) * COLS + (c + ec)]:
                            nsq = nr * COLS + nc
                            tp = board[nsq]
                            if tp:
                                if (tp.isupper()) != is_red:
                                    moves.append((sq, nsq))
                            elif not captures_only:
                                moves.append((sq, nsq))

            elif pt == "A":
                for dr, dc in ADVISOR_MOVES:
                    nr, nc = r + dr, c + dc
                    if in_palace(nr, nc, color):
                        nsq = nr * COLS + nc
                        tp = board[nsq]
                        if tp:
                            if (tp.isupper()) != is_red:
                                moves.append((sq, nsq))
                        elif not captures_only:
                            moves.append((sq, nsq))

            elif pt == "K":
                for dr, dc in ORTHO_DIRS:
                    nr, nc = r + dr, c + dc
                    if in_palace(nr, nc, color):
                        nsq = nr * COLS + nc
                        tp = board[nsq]
                        if tp:
                            if (tp.isupper()) != is_red:
                                moves.append((sq, nsq))
                        elif not captures_only:
                            moves.append((sq, nsq))

            elif pt == "P":
                fwd = -1 if is_red else 1
                nr = r + fwd
                if 0 <= nr < ROWS:
                    nsq = nr * COLS + c
                    tp = board[nsq]
                    if tp:
                        if (tp.isupper()) != is_red:
                            moves.append((sq, nsq))
                    elif not captures_only:
                        moves.append((sq, nsq))
                # Sideways only after crossing river
                crossed = (r <= 4) if is_red else (r >= 5)
                if crossed:
                    for dc in (-1, 1):
                        nc = c + dc
                        if 0 <= nc < COLS:
                            nsq = r * COLS + nc
                            tp = board[nsq]
                            if tp:
                                if (tp.isupper()) != is_red:
                                    moves.append((sq, nsq))
                            elif not captures_only:
                                moves.append((sq, nsq))

        return moves

    def generate_legal_moves(self, captures_only: bool = False) -> List[Tuple[int, int]]:
        color = self.turn
        legal: List[Tuple[int, int]] = []
        for m in self.generate_pseudo_legal_moves(color, captures_only=captures_only):
            self.make_move(m)
            if not self.is_in_check(color):
                legal.append(m)
            self.undo_move()
        return legal

    def is_repetition_draw(self, threshold: int = 3) -> bool:
        return self.hash_counts.get(self.zobrist, 0) >= threshold

    def is_fifty_move_draw(self) -> bool:
        return self.halfmove_clock >= 120

    def is_insufficient_material(self) -> bool:
        # Simplified: if neither side has R, C, H, or P -> draw
        for p in self.board:
            if p and p.upper() in ("R", "C", "H", "P"):
                return False
        return True

    def game_result(self) -> Optional[int]:
        """Return RED (+1) if Red wins, BLACK (-1) if Black wins, 0 for draw, None if ongoing."""
        if self.is_repetition_draw() or self.is_fifty_move_draw() or self.is_insufficient_material():
            return 0
        legal = self.generate_legal_moves()
        if not legal:
            # In Xiangqi, both checkmate and stalemate are a loss for the side with no legal moves
            return -self.turn
        return None

    def format_move_vi(self, move: Tuple[int, int]) -> str:
        """Format a move in readable Vietnamese Xiangqi notation (before making the move)."""
        from_sq, to_sq = move
        p = self.board[from_sq]
        if not p:
            return move_to_uci(move)
        fr, fc = divmod(from_sq, COLS)
        tr, tc = divmod(to_sq, COLS)
        is_red = p.isupper()
        name = PIECE_NAMES_VI[p]

        # File numbering from each player's right (1..9)
        from_file = (9 - fc) if is_red else (fc + 1)
        to_file = (9 - tc) if is_red else (tc + 1)

        if fr == tr:
            action = "bình"
            target = str(to_file)
        else:
            forward = (tr < fr) if is_red else (tr > fr)
            action = "tấn" if forward else "thoái"
            pt = p.upper()
            if pt in ("K", "R", "C", "P"):
                target = str(abs(tr - fr))
            else:
                target = str(to_file)

        # Disambiguate if another same-type piece is on the same file
        same_col = []
        for r in range(ROWS):
            if self.board[r * COLS + fc] == p:
                same_col.append(r)
        prefix = ""
        if len(same_col) >= 2:
            # Red: smaller r is front ("Trước"), larger r is back ("Sau")
            ordered = sorted(same_col) if is_red else sorted(same_col, reverse=True)
            if fr == ordered[0]:
                prefix = "Trước "
            elif fr == ordered[-1]:
                prefix = "Sau "

        return f"{prefix}{name} {from_file} {action} {target}"
