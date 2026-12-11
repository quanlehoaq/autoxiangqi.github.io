/* Pure JS Xiangqi Rules Engine, Alpha-Beta Search, and TD-Leaf(lambda) Self-Learning Trainer.
 * Used automatically when hosted statically (e.g. GitHub Pages) without the Python server.
 */
(function (global) {
  "use strict";

  const RED = 1;
  const BLACK = -1;
  const ROWS = 10;
  const COLS = 9;
  const BOARD_SIZE = 90;
  const MATE_SCORE = 30000;
  const INF = 50000;
  const EVAL_SCALE = 500.0;
  const STORAGE_KEY = "ky_dao_ai_brain_v1";
  const SETTINGS_STORAGE_KEY = "ky_dao_ai_settings_v1";
  const DEFAULT_BOT_LEVEL = "advanced";

  const BOT_LEVELS = [
    {
      id: "beginner",
      level: 1,
      name: "Tập sự",
      icon: "🌱",
      elo: 800,
      depth: 1,
      time_limit_sec: 0.25,
      use_book: false,
      q_max_ply: 0,
      explore_temp: 150.0,
      eval_noise: 70,
      blunder_rate: 0.22,
      accuracy_label: "Thấp",
      description: "Phù hợp người mới tập chơi, hay bỏ sót nước chiến thuật.",
    },
    {
      id: "amateur",
      level: 2,
      name: "Nghiệp dư",
      icon: "🎯",
      elo: 1050,
      depth: 2,
      time_limit_sec: 0.50,
      use_book: false,
      q_max_ply: 2,
      explore_temp: 55.0,
      eval_noise: 30,
      blunder_rate: 0.08,
      accuracy_label: "Cơ bản",
      description: "Biết ăn quân và phòng thủ cơ bản, thỉnh thoảng đi lỗi.",
    },
    {
      id: "intermediate",
      level: 3,
      name: "Trung cấp",
      icon: "♟",
      elo: 1300,
      depth: 2,
      time_limit_sec: 0.85,
      use_book: true,
      q_max_ply: 3,
      explore_temp: 18.0,
      eval_noise: 10,
      blunder_rate: 0.0,
      accuracy_label: "Khá",
      description: "Đánh chắc tay, biết dùng sách khai cuộc và ít mắc sai lầm.",
    },
    {
      id: "advanced",
      level: 4,
      name: "Cao thủ",
      icon: "🔥",
      elo: 1600,
      depth: 3,
      time_limit_sec: 1.40,
      use_book: true,
      q_max_ply: 4,
      explore_temp: 0.0,
      eval_noise: 0,
      blunder_rate: 0.0,
      accuracy_label: "Cao",
      description: "Cân bằng tốc độ và sức tính, khai trung tàn sắc bén.",
    },
    {
      id: "master",
      level: 5,
      name: "Kiện tướng",
      icon: "⚔",
      elo: 1900,
      depth: 4,
      time_limit_sec: 2.80,
      use_book: true,
      q_max_ply: 4,
      explore_temp: 0.0,
      eval_noise: 0,
      blunder_rate: 0.0,
      accuracy_label: "Rất cao",
      description: "Tính sâu 4 nước, xử lý chiến thuật và tàn cuộc chuẩn xác.",
    },
    {
      id: "grandmaster",
      level: 6,
      name: "Đại sư",
      icon: "👑",
      elo: 2200,
      depth: 5,
      time_limit_sec: 4.50,
      use_book: true,
      q_max_ply: 6,
      explore_temp: 0.0,
      eval_noise: 0,
      blunder_rate: 0.0,
      accuracy_label: "Tối đa",
      description: "Sức mạnh tối đa, tính sâu và tìm đòn sát cục tinh vi.",
    },
  ];

  const BOT_LEVELS_BY_ID = Object.fromEntries(BOT_LEVELS.map((l) => [l.id, l]));
  const BOT_LEVELS_BY_NUM = Object.fromEntries(BOT_LEVELS.map((l) => [l.level, l]));

  function getBotLevel(levelKey) {
    if (typeof levelKey === "number") {
      return BOT_LEVELS_BY_NUM[levelKey] || BOT_LEVELS_BY_ID[DEFAULT_BOT_LEVEL];
    }
    if (typeof levelKey === "string") {
      const k = levelKey.trim().toLowerCase();
      if (BOT_LEVELS_BY_ID[k]) return BOT_LEVELS_BY_ID[k];
      if (/^\d+$/.test(k)) return BOT_LEVELS_BY_NUM[Number(k)] || BOT_LEVELS_BY_ID[DEFAULT_BOT_LEVEL];
    }
    return BOT_LEVELS_BY_ID[DEFAULT_BOT_LEVEL];
  }

  const START_FEN = "rheakaehr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RHEAKAEHR r - - 0 1";

  const PIECE_NAMES_VI = {
    K: "Tướng", k: "Tướng",
    A: "Sĩ", a: "Sĩ",
    E: "Tượng", e: "Tượng",
    H: "Mã", h: "Mã",
    R: "Xe", r: "Xe",
    C: "Pháo", c: "Pháo",
    P: "Tốt", p: "Tốt",
  };

  const ALL_PIECES = "KAEHRCPkaehrcp";
  const PIECE_TYPES = ["K", "A", "E", "H", "R", "C", "P"];
  const PIECE_TO_IDX = { K: 0, A: 1, E: 2, H: 3, R: 4, C: 5, P: 6 };
  const MATERIAL_TYPES = ["A", "E", "H", "R", "C", "P"];
  const MAT_TO_IDX = { A: 0, E: 1, H: 2, R: 3, C: 4, P: 5 };

  const NUM_MAT = 6;
  const NUM_PST = 7 * 50;
  const NUM_POS = 12;
  const TOTAL_FEATURES = NUM_MAT + NUM_PST + NUM_POS;
  const PST_OFFSET = NUM_MAT;
  const POS_OFFSET = NUM_MAT + NUM_PST;

  const POS_FEATURE_NAMES = [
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
  ];

  const LEVEL_TITLES = [
    [1, 0, "Cấp 1 · Tập sự"],
    [2, 100, "Cấp 2 · Nhập môn"],
    [3, 250, "Cấp 3 · Nghiệp dư"],
    [4, 500, "Cấp 4 · Kỳ thủ"],
    [5, 850, "Cấp 5 · Cao thủ"],
    [6, 1300, "Cấp 6 · Kiện tướng"],
    [7, 1900, "Cấp 7 · Đại sư"],
    [8, 2600, "Cấp 8 · Quốc thủ"],
    [9, 3500, "Cấp 9 · Kỳ vương"],
    [10, 4800, "Cấp 10 · Độc cô cầu bại"],
  ];

  const PIECE_CAPTURE_VAL = {
    K: 10000, k: 10000, R: 900, r: 900, C: 450, c: 450,
    H: 400, h: 400, E: 200, e: 200, A: 200, a: 200, P: 100, p: 100,
  };

  const HORSE_MOVES = [
    [-2, -1, -1, 0], [-2, 1, -1, 0], [2, -1, 1, 0], [2, 1, 1, 0],
    [-1, -2, 0, -1], [1, -2, 0, -1], [-1, 2, 0, 1], [1, 2, 0, 1],
  ];
  const HORSE_ATTACK_CHECK = [
    [-2, -1, -1, -1], [-2, 1, -1, 1], [2, -1, 1, -1], [2, 1, 1, 1],
    [-1, -2, -1, -1], [1, -2, 1, -1], [-1, 2, -1, 1], [1, 2, 1, 1],
  ];
  const ELEPHANT_MOVES = [
    [-2, -2, -1, -1], [-2, 2, -1, 1], [2, -2, 1, -1], [2, 2, 1, 1],
  ];
  const ADVISOR_MOVES = [[-1, -1], [-1, 1], [1, -1], [1, 1]];
  const ORTHO_DIRS = [[-1, 0], [1, 0], [0, -1], [0, 1]];

  // Deterministic 32-bit Zobrist pairs (hi, lo) for exact JS keys
  let seed = 20261203;
  function nextRand32() {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed;
  }
  const ZOBRIST_HI = {};
  const ZOBRIST_LO = {};
  for (const p of ALL_PIECES) {
    ZOBRIST_HI[p] = new Uint32Array(BOARD_SIZE);
    ZOBRIST_LO[p] = new Uint32Array(BOARD_SIZE);
    for (let i = 0; i < BOARD_SIZE; i++) {
      ZOBRIST_HI[p][i] = nextRand32();
      ZOBRIST_LO[p][i] = nextRand32();
    }
  }
  const ZOBRIST_SIDE_HI = nextRand32();
  const ZOBRIST_SIDE_LO = nextRand32();

  function isUpper(p) {
    return p >= "A" && p <= "Z";
  }

  function sqToUci(sq) {
    const r = Math.floor(sq / COLS);
    const c = sq % COLS;
    return String.fromCharCode(97 + c) + String(9 - r);
  }

  function uciToSq(s) {
    const c = s.charCodeAt(0) - 97;
    const r = 9 - parseInt(s[1], 10);
    return r * COLS + c;
  }

  function moveToUci(m) {
    return sqToUci(m[0]) + sqToUci(m[1]);
  }

  function uciToMove(uci) {
    return [uciToSq(uci.slice(0, 2)), uciToSq(uci.slice(2, 4))];
  }

  function inPalace(r, c, color) {
    if (c < 3 || c > 5) return false;
    return color === RED ? r >= 7 && r <= 9 : r >= 0 && r <= 2;
  }

  class XiangqiBoard {
    constructor(fen = START_FEN) {
      this.board = new Array(BOARD_SIZE).fill("");
      this.turn = RED;
      this.halfmoveClock = 0;
      this.fullmoveNumber = 1;
      this.redKing = -1;
      this.blackKing = -1;
      this.zhi = 0;
      this.zlo = 0;
      this.undoStack = [];
      this.hashHistory = [];
      this.hashCounts = new Map();
      this.loadFen(fen);
    }

    hashKey() {
      return `${this.zhi >>> 0}_${this.zlo >>> 0}`;
    }

    loadFen(fen) {
      const parts = fen.trim().split(/\s+/);
      const rows = parts[0].split("/");
      this.board.fill("");
      this.redKing = -1;
      this.blackKing = -1;
      this.zhi = 0;
      this.zlo = 0;
      const alias = { N: "H", n: "h", B: "E", b: "e" };

      for (let r = 0; r < ROWS; r++) {
        let c = 0;
        for (const ch of rows[r]) {
          if (ch >= "1" && ch <= "9") {
            c += parseInt(ch, 10);
          } else {
            const p = alias[ch] || ch;
            const sq = r * COLS + c;
            this.board[sq] = p;
            this.zhi ^= ZOBRIST_HI[p][sq];
            this.zlo ^= ZOBRIST_LO[p][sq];
            if (p === "K") this.redKing = sq;
            else if (p === "k") this.blackKing = sq;
            c++;
          }
        }
      }
      const side = (parts[1] || "r").toLowerCase();
      this.turn = side === "r" || side === "w" ? RED : BLACK;
      if (this.turn === BLACK) {
        this.zhi ^= ZOBRIST_SIDE_HI;
        this.zlo ^= ZOBRIST_SIDE_LO;
      }
      this.halfmoveClock = 0;
      this.fullmoveNumber = 1;
      this.undoStack = [];
      const hk = this.hashKey();
      this.hashHistory = [hk];
      this.hashCounts = new Map([[hk, 1]]);
    }

    toFen() {
      const rows = [];
      for (let r = 0; r < ROWS; r++) {
        let empty = 0;
        let rowStr = "";
        for (let c = 0; c < COLS; c++) {
          const p = this.board[r * COLS + c];
          if (!p) {
            empty++;
          } else {
            if (empty) { rowStr += empty; empty = 0; }
            rowStr += p;
          }
        }
        if (empty) rowStr += empty;
        rows.push(rowStr);
      }
      const side = this.turn === RED ? "r" : "b";
      return `${rows.join("/")} ${side} - - ${this.halfmoveClock} ${this.fullmoveNumber}`;
    }

    clone() {
      const b = new XiangqiBoard(START_FEN);
      b.board = this.board.slice();
      b.turn = this.turn;
      b.halfmoveClock = this.halfmoveClock;
      b.fullmoveNumber = this.fullmoveNumber;
      b.redKing = this.redKing;
      b.blackKing = this.blackKing;
      b.zhi = this.zhi;
      b.zlo = this.zlo;
      b.undoStack = this.undoStack.slice();
      b.hashHistory = this.hashHistory.slice();
      b.hashCounts = new Map(this.hashCounts);
      return b;
    }

    makeMove(move) {
      const [fromSq, toSq] = move;
      const piece = this.board[fromSq];
      const captured = this.board[toSq];
      this.undoStack.push([
        fromSq, toSq, captured, this.zhi, this.zlo,
        this.halfmoveClock, this.redKing, this.blackKing,
      ]);

      this.zhi ^= ZOBRIST_HI[piece][fromSq];
      this.zlo ^= ZOBRIST_LO[piece][fromSq];
      if (captured) {
        this.zhi ^= ZOBRIST_HI[captured][toSq];
        this.zlo ^= ZOBRIST_LO[captured][toSq];
        this.halfmoveClock = 0;
      } else {
        this.halfmoveClock++;
      }

      this.board[toSq] = piece;
      this.board[fromSq] = "";
      this.zhi ^= ZOBRIST_HI[piece][toSq];
      this.zlo ^= ZOBRIST_LO[piece][toSq];

      if (piece === "K") this.redKing = toSq;
      else if (piece === "k") this.blackKing = toSq;

      if (this.turn === BLACK) this.fullmoveNumber++;
      this.turn = -this.turn;
      this.zhi ^= ZOBRIST_SIDE_HI;
      this.zlo ^= ZOBRIST_SIDE_LO;

      const hk = this.hashKey();
      this.hashHistory.push(hk);
      this.hashCounts.set(hk, (this.hashCounts.get(hk) || 0) + 1);
    }

    undoMove() {
      if (!this.undoStack.length) return;
      const curHk = this.hashHistory.pop();
      const cnt = (this.hashCounts.get(curHk) || 1) - 1;
      if (cnt <= 0) this.hashCounts.delete(curHk);
      else this.hashCounts.set(curHk, cnt);

      const [fromSq, toSq, captured, pzhi, pzlo, phm, prk, pbk] = this.undoStack.pop();
      const piece = this.board[toSq];
      this.board[fromSq] = piece;
      this.board[toSq] = captured;
      this.zhi = pzhi;
      this.zlo = pzlo;
      this.halfmoveClock = phm;
      this.redKing = prk;
      this.blackKing = pbk;
      this.turn = -this.turn;
      if (this.turn === BLACK) this.fullmoveNumber--;
    }

    makeNullMove() {
      const prev = [this.zhi, this.zlo];
      this.turn = -this.turn;
      this.zhi ^= ZOBRIST_SIDE_HI;
      this.zlo ^= ZOBRIST_SIDE_LO;
      return prev;
    }

    undoNullMove(prev) {
      this.turn = -this.turn;
      this.zhi = prev[0];
      this.zlo = prev[1];
    }

    isInCheck(color) {
      const kingSq = color === RED ? this.redKing : this.blackKing;
      if (kingSq < 0) return true;
      const kr = Math.floor(kingSq / COLS);
      const kc = kingSq % COLS;

      const eRook = color === RED ? "r" : "R";
      const eCannon = color === RED ? "c" : "C";
      const eKing = color === RED ? "k" : "K";
      const eHorse = color === RED ? "h" : "H";
      const ePawn = color === RED ? "p" : "P";

      for (const [dr, dc] of ORTHO_DIRS) {
        let r = kr + dr, c = kc + dc;
        let screenSeen = false;
        let dist = 1;
        while (r >= 0 && r < ROWS && c >= 0 && c < COLS) {
          const p = this.board[r * COLS + c];
          if (p) {
            if (!screenSeen) {
              if (p === eRook || p === eKing) return true;
              if (dist === 1 && p === ePawn) {
                if (color === RED ? (dr === -1 || dr === 0) : (dr === 1 || dr === 0)) {
                  return true;
                }
              }
              screenSeen = true;
            } else {
              if (p === eCannon) return true;
              break;
            }
          }
          r += dr; c += dc; dist++;
        }
      }

      for (const [dr, dc, ldr, ldc] of HORSE_ATTACK_CHECK) {
        const hr = kr + dr, hc = kc + dc;
        if (hr >= 0 && hr < ROWS && hc >= 0 && hc < COLS) {
          if (this.board[hr * COLS + hc] === eHorse) {
            if (!this.board[(kr + ldr) * COLS + (kc + ldc)]) return true;
          }
        }
      }
      return false;
    }

    generatePseudoLegalMoves(color, capturesOnly = false) {
      const moves = [];
      const b = this.board;
      const isRed = color === RED;

      for (let sq = 0; sq < BOARD_SIZE; sq++) {
        const p = b[sq];
        if (!p || isUpper(p) !== isRed) continue;
        const r = Math.floor(sq / COLS);
        const c = sq % COLS;
        const pt = p.toUpperCase();

        if (pt === "R") {
          for (const [dr, dc] of ORTHO_DIRS) {
            let nr = r + dr, nc = c + dc;
            while (nr >= 0 && nr < ROWS && nc >= 0 && nc < COLS) {
              const nsq = nr * COLS + nc;
              const tp = b[nsq];
              if (!tp) {
                if (!capturesOnly) moves.push([sq, nsq]);
              } else {
                if (isUpper(tp) !== isRed) moves.push([sq, nsq]);
                break;
              }
              nr += dr; nc += dc;
            }
          }
        } else if (pt === "C") {
          for (const [dr, dc] of ORTHO_DIRS) {
            let nr = r + dr, nc = c + dc;
            let jumped = false;
            while (nr >= 0 && nr < ROWS && nc >= 0 && nc < COLS) {
              const nsq = nr * COLS + nc;
              const tp = b[nsq];
              if (!jumped) {
                if (!tp) { if (!capturesOnly) moves.push([sq, nsq]); }
                else jumped = true;
              } else if (tp) {
                if (isUpper(tp) !== isRed) moves.push([sq, nsq]);
                break;
              }
              nr += dr; nc += dc;
            }
          }
        } else if (pt === "H") {
          for (const [dr, dc, ldr, ldc] of HORSE_MOVES) {
            const lr = r + ldr, lc = c + ldc;
            if (lr >= 0 && lr < ROWS && lc >= 0 && lc < COLS && !b[lr * COLS + lc]) {
              const nr = r + dr, nc = c + dc;
              if (nr >= 0 && nr < ROWS && nc >= 0 && nc < COLS) {
                const nsq = nr * COLS + nc;
                const tp = b[nsq];
                if (tp) { if (isUpper(tp) !== isRed) moves.push([sq, nsq]); }
                else if (!capturesOnly) moves.push([sq, nsq]);
              }
            }
          }
        } else if (pt === "E") {
          for (const [dr, dc, er, ec] of ELEPHANT_MOVES) {
            const nr = r + dr, nc = c + dc;
            if (nr >= 0 && nr < ROWS && nc >= 0 && nc < COLS) {
              if (isRed && nr < 5) continue;
              if (!isRed && nr > 4) continue;
              if (!b[(r + er) * COLS + (c + ec)]) {
                const nsq = nr * COLS + nc;
                const tp = b[nsq];
                if (tp) { if (isUpper(tp) !== isRed) moves.push([sq, nsq]); }
                else if (!capturesOnly) moves.push([sq, nsq]);
              }
            }
          }
        } else if (pt === "A") {
          for (const [dr, dc] of ADVISOR_MOVES) {
            const nr = r + dr, nc = c + dc;
            if (inPalace(nr, nc, color)) {
              const nsq = nr * COLS + nc;
              const tp = b[nsq];
              if (tp) { if (isUpper(tp) !== isRed) moves.push([sq, nsq]); }
              else if (!capturesOnly) moves.push([sq, nsq]);
            }
          }
        } else if (pt === "K") {
          for (const [dr, dc] of ORTHO_DIRS) {
            const nr = r + dr, nc = c + dc;
            if (inPalace(nr, nc, color)) {
              const nsq = nr * COLS + nc;
              const tp = b[nsq];
              if (tp) { if (isUpper(tp) !== isRed) moves.push([sq, nsq]); }
              else if (!capturesOnly) moves.push([sq, nsq]);
            }
          }
        } else if (pt === "P") {
          const fwd = isRed ? -1 : 1;
          const nr = r + fwd;
          if (nr >= 0 && nr < ROWS) {
            const nsq = nr * COLS + c;
            const tp = b[nsq];
            if (tp) { if (isUpper(tp) !== isRed) moves.push([sq, nsq]); }
            else if (!capturesOnly) moves.push([sq, nsq]);
          }
          const crossed = isRed ? r <= 4 : r >= 5;
          if (crossed) {
            for (const dc of [-1, 1]) {
              const nc = c + dc;
              if (nc >= 0 && nc < COLS) {
                const nsq = r * COLS + nc;
                const tp = b[nsq];
                if (tp) { if (isUpper(tp) !== isRed) moves.push([sq, nsq]); }
                else if (!capturesOnly) moves.push([sq, nsq]);
              }
            }
          }
        }
      }
      return moves;
    }

    generateLegalMoves(capturesOnly = false) {
      const color = this.turn;
      const legal = [];
      for (const m of this.generatePseudoLegalMoves(color, capturesOnly)) {
        this.makeMove(m);
        if (!this.isInCheck(color)) legal.push(m);
        this.undoMove();
      }
      return legal;
    }

    isRepetitionDraw(threshold = 3) {
      return (this.hashCounts.get(this.hashKey()) || 0) >= threshold;
    }

    isFiftyMoveDraw() {
      return this.halfmoveClock >= 120;
    }

    isInsufficientMaterial() {
      for (const p of this.board) {
        if (p && "RCHP".includes(p.toUpperCase())) return false;
      }
      return true;
    }

    gameResult() {
      if (this.isRepetitionDraw() || this.isFiftyMoveDraw() || this.isInsufficientMaterial()) return 0;
      if (this.generateLegalMoves().length === 0) return -this.turn;
      return null;
    }

    formatMoveVi(move) {
      const [fromSq, toSq] = move;
      const p = this.board[fromSq];
      if (!p) return moveToUci(move);
      const fr = Math.floor(fromSq / COLS), fc = fromSq % COLS;
      const tr = Math.floor(toSq / COLS), tc = toSq % COLS;
      const isRed = isUpper(p);
      const name = PIECE_NAMES_VI[p];
      const fromFile = isRed ? 9 - fc : fc + 1;
      const toFile = isRed ? 9 - tc : tc + 1;

      let action, target;
      if (fr === tr) {
        action = "bình";
        target = String(toFile);
      } else {
        const forward = isRed ? tr < fr : tr > fr;
        action = forward ? "tấn" : "thoái";
        const pt = p.toUpperCase();
        target = "KRCP".includes(pt) ? String(Math.abs(tr - fr)) : String(toFile);
      }
      const sameCol = [];
      for (let r = 0; r < ROWS; r++) {
        if (this.board[r * COLS + fc] === p) sameCol.push(r);
      }
      let prefix = "";
      if (sameCol.length >= 2) {
        sameCol.sort((a, b) => (isRed ? a - b : b - a));
        if (fr === sameCol[0]) prefix = "Trước ";
        else if (fr === sameCol[sameCol.length - 1]) prefix = "Sau ";
      }
      return `${prefix}${name} ${fromFile} ${action} ${target}`;
    }
  }

  function defaultWeights() {
    const w = new Array(TOTAL_FEATURES).fill(0);
    const baseMat = { A: 180, E: 190, H: 390, R: 860, C: 430, P: 95 };
    for (const [p, v] of Object.entries(baseMat)) w[MAT_TO_IDX[p]] = v;

    for (let r = 0; r < ROWS; r++) {
      for (let c5 = 0; c5 < 5; c5++) {
        w[PST_OFFSET + PIECE_TO_IDX.P * 50 + r * 5 + c5] = r <= 4 ? 25 + (4 - r) * 12 + c5 * 4 : 0;
        w[PST_OFFSET + PIECE_TO_IDX.H * 50 + r * 5 + c5] = c5 * 4 + (r >= 2 ? (9 - r) * 2 : -5);
        if (c5 === 4 && r >= 4 && r <= 7) w[PST_OFFSET + PIECE_TO_IDX.C * 50 + r * 5 + c5] = 18;
        w[PST_OFFSET + PIECE_TO_IDX.R * 50 + r * 5 + c5] = c5 * 2 + (r >= 2 && r <= 6 ? 6 : 0);
      }
    }

    w[POS_OFFSET + 0] = 15;
    w[POS_OFFSET + 1] = 22;
    w[POS_OFFSET + 2] = 10;
    w[POS_OFFSET + 3] = 20;
    w[POS_OFFSET + 4] = 20;
    w[POS_OFFSET + 5] = 14;
    w[POS_OFFSET + 6] = 18;
    w[POS_OFFSET + 7] = 12;
    w[POS_OFFSET + 8] = -35;
    w[POS_OFFSET + 9] = 12;
    w[POS_OFFSET + 10] = 10;
    w[POS_OFFSET + 11] = 16;
    return w;
  }

  function computeLevel(xp) {
    let cur = LEVEL_TITLES[0];
    let nxtXp = LEVEL_TITLES[1][1];
    for (let i = 0; i < LEVEL_TITLES.length; i++) {
      if (xp >= LEVEL_TITLES[i][1]) {
        cur = LEVEL_TITLES[i];
        nxtXp = i + 1 < LEVEL_TITLES.length ? LEVEL_TITLES[i + 1][1] : cur[1] + 2000;
      }
    }
    return [cur[0], cur[2], cur[1], nxtXp];
  }

  class BotBrain {
    constructor() {
      this.baselineWeights = defaultWeights();
      this.reset(false);
      this.load();
    }

    reset(saveAfter = true) {
      this.weights = defaultWeights();
      this.elo = 1000.0;
      this.xp = 0;
      this.selfPlayGames = 0;
      this.humanGames = 0;
      this.humanWins = 0;
      this.humanLosses = 0;
      this.humanDraws = 0;
      this.selfRedWins = 0;
      this.selfBlackWins = 0;
      this.selfDraws = 0;
      this.learningUpdates = 0;
      this.eloHistory = [{ step: 0, elo: 1000.0, xp: 0 }];
      this.openingBook = {};
      if (saveAfter) this.save();
    }

    load() {
      try {
        const raw = global.localStorage.getItem(STORAGE_KEY);
        if (!raw) return;
        const d = JSON.parse(raw);
        if (Array.isArray(d.weights) && d.weights.length === TOTAL_FEATURES) {
          this.weights = d.weights.map(Number);
        }
        this.elo = Number(d.elo ?? 1000);
        this.xp = Number(d.xp ?? 0);
        this.selfPlayGames = Number(d.selfPlayGames ?? 0);
        this.humanGames = Number(d.humanGames ?? 0);
        this.humanWins = Number(d.humanWins ?? 0);
        this.humanLosses = Number(d.humanLosses ?? 0);
        this.humanDraws = Number(d.humanDraws ?? 0);
        this.learningUpdates = Number(d.learningUpdates ?? 0);
        this.eloHistory = d.eloHistory || [{ step: 0, elo: this.elo, xp: this.xp }];
        this.openingBook = d.openingBook || {};
      } catch (_) {}
    }

    save() {
      try {
        global.localStorage.setItem(STORAGE_KEY, JSON.stringify({
          weights: this.weights.map((x) => Math.round(x * 10000) / 10000),
          elo: Math.round(this.elo * 10) / 10,
          xp: this.xp,
          selfPlayGames: this.selfPlayGames,
          humanGames: this.humanGames,
          humanWins: this.humanWins,
          humanLosses: this.humanLosses,
          humanDraws: this.humanDraws,
          learningUpdates: this.learningUpdates,
          eloHistory: this.eloHistory.slice(-120),
          openingBook: this.openingBook,
        }));
      } catch (_) {}
    }

    static extractFeatures(board) {
      const phi = new Float64Array(TOTAL_FEATURES);
      const b = board.board;
      const rpf = new Int32Array(COLS);
      const bpf = new Int32Array(COLS);
      const rRooks = [], bRooks = [], rCannons = [], bCannons = [];
      let rAdv = 0, bAdv = 0, rEle = 0, bEle = 0, rMat = 0, bMat = 0;

      for (let sq = 0; sq < BOARD_SIZE; sq++) {
        const p = b[sq];
        if (!p) continue;
        const r = Math.floor(sq / COLS), c = sq % COLS;
        const c5 = c <= 4 ? c : 8 - c;
        const pt = p.toUpperCase();
        const pIdx = PIECE_TO_IDX[pt];

        if (isUpper(p)) {
          if (pt !== "K") phi[MAT_TO_IDX[pt]] += 1;
          phi[PST_OFFSET + pIdx * 50 + r * 5 + c5] += 1;
          if (pt === "P") {
            rpf[c]++;
            if (r <= 4) {
              phi[POS_OFFSET + 4] += 1;
              if ((c > 0 && b[sq - 1] === "P") || (c < 8 && b[sq + 1] === "P")) phi[POS_OFFSET + 5] += 1;
            }
          } else if (pt === "R") { rRooks.push([r, c]); rMat++; }
          else if (pt === "C") { rCannons.push([r, c]); rMat++; if (c === 4) phi[POS_OFFSET + 3] += 1; }
          else if (pt === "H") { rMat++; if (c >= 2 && c <= 6 && r >= 2 && r <= 7) phi[POS_OFFSET + 9] += 1; }
          else if (pt === "A") rAdv++;
          else if (pt === "E") rEle++;
        } else {
          if (pt !== "K") phi[MAT_TO_IDX[pt]] -= 1;
          const mr = 9 - r;
          phi[PST_OFFSET + pIdx * 50 + mr * 5 + c5] -= 1;
          if (pt === "p" || pt === "P") {
            bpf[c]++;
            if (r >= 5) {
              phi[POS_OFFSET + 4] -= 1;
              if ((c > 0 && b[sq - 1] === "p") || (c < 8 && b[sq + 1] === "p")) phi[POS_OFFSET + 5] -= 1;
            }
          } else if (pt === "R") { bRooks.push([r, c]); bMat++; }
          else if (pt === "C") { bCannons.push([r, c]); bMat++; if (c === 4) phi[POS_OFFSET + 3] -= 1; }
          else if (pt === "H") { bMat++; if (c >= 2 && c <= 6 && r >= 2 && r <= 7) phi[POS_OFFSET + 9] -= 1; }
          else if (pt === "A") bAdv++;
          else if (pt === "E") bEle++;
        }
      }

      phi[POS_OFFSET + 0] = board.turn === RED ? 1 : -1;
      for (const [, c] of rRooks) if (rpf[c] === 0) phi[POS_OFFSET + (bpf[c] === 0 ? 1 : 2)] += 1;
      for (const [, c] of bRooks) if (bpf[c] === 0) phi[POS_OFFSET + (rpf[c] === 0 ? 1 : 2)] -= 1;

      phi[POS_OFFSET + 6] = (rAdv === 2 ? 1 : 0) - (bAdv === 2 ? 1 : 0);
      phi[POS_OFFSET + 7] = (rEle === 2 ? 1 : 0) - (bEle === 2 ? 1 : 0);

      if (board.redKing >= 0) {
        const rkR = Math.floor(board.redKing / COLS), rkC = board.redKing % COLS;
        for (const [br, bc] of bRooks.concat(bCannons)) {
          if (bc === rkC) {
            let bl = 0;
            for (let rr = br + 1; rr < rkR; rr++) if (b[rr * COLS + rkC]) bl++;
            if (bl <= 1) phi[POS_OFFSET + 8] += 1;
          }
        }
      }
      if (board.blackKing >= 0) {
        const bkR = Math.floor(board.blackKing / COLS), bkC = board.blackKing % COLS;
        for (const [rr, rc] of rRooks.concat(rCannons)) {
          if (rc === bkC) {
            let bl = 0;
            for (let r0 = bkR + 1; r0 < rr; r0++) if (b[r0 * COLS + bkC]) bl++;
            if (bl <= 1) phi[POS_OFFSET + 8] -= 1;
          }
        }
      }

      if (rCannons.length === 2 && (rCannons[0][0] === rCannons[1][0] || rCannons[0][1] === rCannons[1][1])) phi[POS_OFFSET + 10] += 1;
      if (bCannons.length === 2 && (bCannons[0][0] === bCannons[1][0] || bCannons[0][1] === bCannons[1][1])) phi[POS_OFFSET + 10] -= 1;

      if (rMat + bMat <= 6) {
        for (let sq = 0; sq < BOARD_SIZE; sq++) {
          const p = b[sq];
          if (p === "P") { const r = Math.floor(sq / COLS); if (r <= 4) phi[POS_OFFSET + 11] += (5 - r) * 0.35; }
          else if (p === "p") { const r = Math.floor(sq / COLS); if (r >= 5) phi[POS_OFFSET + 11] -= (r - 4) * 0.35; }
        }
      }
      return phi;
    }

    static evaluateRedFast(board, w) {
      const phi = BotBrain.extractFeatures(board);
      let s = 0;
      for (let i = 0; i < TOTAL_FEATURES; i++) s += w[i] * phi[i];
      return Math.trunc(s);
    }

    tdLeafUpdate(leafFeatures, leafScoresCp, outcomeRed, lr = 0.4, lam = 0.7) {
      const n = leafFeatures.length;
      if (!n) return 0;
      const rVals = leafScoresCp.map((s) => Math.tanh(s / EVAL_SCALE));
      rVals.push(outcomeRed);
      const deltas = [];
      for (let t = 0; t < n; t++) deltas.push(rVals[t + 1] - rVals[t]);

      const errors = new Array(n).fill(0);
      let acc = 0;
      for (let t = n - 1; t >= 0; t--) {
        acc = deltas[t] + lam * acc;
        errors[t] = acc;
      }

      const grad = new Float64Array(TOTAL_FEATURES);
      for (let t = 0; t < n; t++) {
        const deriv = 1 - rVals[t] * rVals[t];
        const factor = errors[t] * deriv;
        const f = leafFeatures[t];
        for (let i = 0; i < TOTAL_FEATURES; i++) grad[i] += factor * f[i];
      }

      const bounds = [[100, 320], [100, 320], [260, 620], [650, 1250], [300, 680], [55, 220]];
      for (let i = 0; i < TOTAL_FEATURES; i++) {
        const reg = 0.002 * (this.weights[i] - this.baselineWeights[i]);
        let nw = this.weights[i] + lr * (grad[i] / n) - reg;
        if (i < NUM_MAT) nw = Math.max(bounds[i][0], Math.min(bounds[i][1], nw));
        else if (i < POS_OFFSET) nw = Math.max(-120, Math.min(160, nw));
        else nw = Math.max(-100, Math.min(100, nw));
        this.weights[i] = nw;
      }
      this.learningUpdates++;
      let absErr = 0;
      for (const e of errors) absErr += Math.abs(e);
      return absErr / n;
    }

    recordOpeningExperience(movesTaken, outcomeRed, maxPlies = 16) {
      for (const [hk, uci] of movesTaken.slice(0, maxPlies)) {
        if (!this.openingBook[hk]) this.openingBook[hk] = {};
        const entry = this.openingBook[hk][uci];
        if (!entry) this.openingBook[hk][uci] = [1, outcomeRed];
        else { entry[0]++; entry[1] += outcomeRed; }
      }
    }

    queryOpeningBook(hk, side, legalUcis, minVisits = 3) {
      const bucket = this.openingBook[hk];
      if (!bucket) return null;
      let total = 0;
      for (const v of Object.values(bucket)) total += v[0];
      if (total < minVisits) return null;

      let bestUci = null, bestScore = -999;
      for (const [uci, [visits, redSum]] of Object.entries(bucket)) {
        if (legalUcis && !legalUcis.has(uci)) continue;
        if (visits < 2) continue;
        const avgVal = (side * redSum) / visits;
        const conf = Math.min(1, visits / 8);
        const sc = avgVal * conf + 0.02 * Math.log(visits + 1);
        if (avgVal > -0.05 && sc > bestScore) { bestScore = sc; bestUci = uci; }
      }
      return bestUci;
    }

    getSummary() {
      const [level, title, floorXp, nextXp] = computeLevel(this.xp);
      const w = this.weights;
      const pstMaps = {};
      for (const [key, label] of [["R", "Xe"], ["C", "Pháo"], ["H", "Mã"], ["P", "Tốt"]]) {
        const idx = PIECE_TO_IDX[key];
        const grid = [];
        for (let r = 0; r < ROWS; r++) {
          const row = [];
          for (let c = 0; c < COLS; c++) {
            const c5 = c <= 4 ? c : 8 - c;
            row.push(Math.round(w[PST_OFFSET + idx * 50 + r * 5 + c5] * 10) / 10);
          }
          grid.push(row);
        }
        pstMaps[key] = { label, grid };
      }

      return {
        level, title, xp: this.xp, floor_xp: floorXp, next_xp: nextXp,
        elo: Math.round(this.elo * 10) / 10,
        self_play_games: this.selfPlayGames,
        human_games: this.humanGames,
        human_wins: this.humanWins,
        human_losses: this.humanLosses,
        human_draws: this.humanDraws,
        learning_updates: this.learningUpdates,
        opening_positions: Object.keys(this.openingBook).length,
        material_weights: {
          "Sĩ": Math.round(w[0] * 10) / 10,
          "Tượng": Math.round(w[1] * 10) / 10,
          "Mã": Math.round(w[2] * 10) / 10,
          "Xe": Math.round(w[3] * 10) / 10,
          "Pháo": Math.round(w[4] * 10) / 10,
          "Tốt": Math.round(w[5] * 10) / 10,
        },
        positional_weights: POS_FEATURE_NAMES.map((name, i) => ({
          name,
          value: Math.round(w[POS_OFFSET + i] * 10) / 10,
        })),
        pst_maps: pstMaps,
        elo_history: this.eloHistory.slice(-80),
      };
    }
  }

  class XiangqiAI {
    constructor(brain) {
      this.brain = brain;
      this.tt = new Map();
      this.killers = Array.from({ length: 32 }, () => [null, null]);
      this.history = new Map();
      this.nodes = 0;
      this.deadline = 0;
      this.weights = [];
      this.qMaxPly = 4;
    }

    _scoreMove(board, m, ttMove, ply) {
      if (ttMove && m[0] === ttMove[0] && m[1] === ttMove[1]) return 10000000;
      const cap = board.board[m[1]];
      if (cap) {
        const att = board.board[m[0]];
        return 1000000 + (PIECE_CAPTURE_VAL[cap] || 0) * 16 - (PIECE_CAPTURE_VAL[att] || 0);
      }
      if (ply < 32) {
        const k = this.killers[ply];
        if (k[0] && k[0][0] === m[0] && k[0][1] === m[1]) return 500000;
        if (k[1] && k[1][0] === m[0] && k[1][1] === m[1]) return 400000;
      }
      return this.history.get((m[0] << 7) | m[1]) || 0;
    }

    _quiescence(board, alpha, beta, ply, qPly) {
      this.nodes++;
      if ((this.nodes & 511) === 0 && this.deadline > 0 && performance.now() >= this.deadline) {
        throw new Error("TIMEOUT");
      }
      const us = board.turn;
      if (board.isRepetitionDraw(3)) return [0, []];
      const inCheck = board.isInCheck(us);
      const standPat = BotBrain.evaluateRedFast(board, this.weights) * us;

      if (!inCheck) {
        if (standPat >= beta) return [beta, []];
        if (standPat > alpha) alpha = standPat;
        if (qPly >= this.qMaxPly) return [alpha, []];
      } else if (qPly >= this.qMaxPly) {
        return [standPat, []];
      }

      const moves = board.generatePseudoLegalMoves(us, !inCheck);
      moves.sort((a, b) => this._scoreMove(board, b, null, ply) - this._scoreMove(board, a, null, ply));

      let bestPv = [], legalCount = 0;
      for (const m of moves) {
        board.makeMove(m);
        if (board.isInCheck(us)) { board.undoMove(); continue; }
        legalCount++;
        const [sc, childPv] = this._quiescence(board, -beta, -alpha, ply + 1, qPly + 1);
        const score = -sc;
        board.undoMove();
        if (score >= beta) return [beta, []];
        if (score > alpha) { alpha = score; bestPv = [m, ...childPv]; }
      }
      if (inCheck && legalCount === 0) return [-MATE_SCORE + ply, []];
      return [alpha, bestPv];
    }

    _negamax(board, depth, alpha, beta, ply, allowNull = true) {
      this.nodes++;
      if ((this.nodes & 511) === 0 && this.deadline > 0 && performance.now() >= this.deadline) {
        throw new Error("TIMEOUT");
      }
      if (ply > 0 && board.isRepetitionDraw(3)) return [0, []];
      if (board.isFiftyMoveDraw()) return [0, []];

      const us = board.turn;
      const inCheck = board.isInCheck(us);
      if (inCheck && ply < 8) depth++;
      if (depth <= 0) return this._quiescence(board, alpha, beta, ply, 0);

      const hk = board.hashKey();
      const tt = this.tt.get(hk);
      let ttMove = null;
      if (tt) {
        ttMove = tt[3];
        if (tt[0] >= depth && ply > 0) {
          if (tt[1] === 0) return [tt[2], ttMove ? [ttMove] : []];
          if (tt[1] === 1 && tt[2] >= beta) return [tt[2], ttMove ? [ttMove] : []];
          if (tt[1] === 2 && tt[2] <= alpha) return [tt[2], ttMove ? [ttMove] : []];
        }
      }

      if (allowNull && !inCheck && depth >= 3 && ply > 0) {
        const prev = board.makeNullMove();
        const [nsc] = this._negamax(board, depth - 3, -beta, -beta + 1, ply + 1, false);
        board.undoNullMove(prev);
        if (-nsc >= beta) return [beta, []];
      }

      const moves = board.generatePseudoLegalMoves(us, false);
      moves.sort((a, b) => this._scoreMove(board, b, ttMove, ply) - this._scoreMove(board, a, ttMove, ply));

      const origAlpha = alpha;
      let bestScore = -INF, bestMove = null, bestPv = [], legalCount = 0;

      for (const m of moves) {
        board.makeMove(m);
        if (board.isInCheck(us)) { board.undoMove(); continue; }
        legalCount++;

        let score, childPv;
        if (legalCount >= 6 && depth >= 3 && !inCheck && !board.board[m[1]] && !(ttMove && m[0] === ttMove[0] && m[1] === ttMove[1])) {
          [score, childPv] = this._negamax(board, depth - 2, -alpha - 1, -alpha, ply + 1, true);
          score = -score;
          if (score > alpha) {
            [score, childPv] = this._negamax(board, depth - 1, -beta, -alpha, ply + 1, true);
            score = -score;
          }
        } else {
          [score, childPv] = this._negamax(board, depth - 1, -beta, -alpha, ply + 1, true);
          score = -score;
        }
        board.undoMove();

        if (score > bestScore) { bestScore = score; bestMove = m; bestPv = [m, ...childPv]; }
        if (score > alpha) alpha = score;
        if (alpha >= beta) {
          if (!board.board[m[1]] && ply < 32) {
            if (!this.killers[ply][0] || this.killers[ply][0][0] !== m[0] || this.killers[ply][0][1] !== m[1]) {
              this.killers[ply][1] = this.killers[ply][0];
              this.killers[ply][0] = m;
            }
            const hKey = (m[0] << 7) | m[1];
            this.history.set(hKey, (this.history.get(hKey) || 0) + depth * depth);
          }
          break;
        }
      }

      if (legalCount === 0) return [-MATE_SCORE + ply, []];
      if (bestMove) {
        const flag = bestScore <= origAlpha ? 2 : (bestScore >= beta ? 1 : 0);
        if (this.tt.size > 120000) this.tt.clear();
        this.tt.set(hk, [depth, flag, bestScore, bestMove]);
      }
      return [bestScore, bestPv];
    }

    search(
      board,
      {
        maxDepth = 3,
        timeLimitMs = 1400,
        weights = null,
        useBook = true,
        exploreTemp = 0,
        qMaxPly = 4,
        evalNoise = 0,
        blunderRate = 0,
      } = {}
    ) {
      const start = performance.now();
      this.qMaxPly = Math.max(0, Number(qMaxPly));
      this.weights = weights ? weights.slice() : this.brain.weights.slice();
      const legal = board.generateLegalMoves();
      if (!legal.length) return { move: null, scoreCp: -MATE_SCORE, scoreRedCp: -MATE_SCORE * board.turn, depth: 0, nodes: 0, elapsedMs: 0, pv: [], leafFeatures: null, leafScoreRed: 0, fromBook: false };

      if (useBook && this.brain && blunderRate <= 0 && exploreTemp <= 25 && board.undoStack.length < 16) {
        const legalSet = new Set(legal.map(moveToUci));
        const bUci = this.brain.queryOpeningBook(board.hashKey(), board.turn, legalSet);
        if (bUci) {
          const bm = uciToMove(bUci);
          board.makeMove(bm);
          const phi = BotBrain.extractFeatures(board);
          const redSc = BotBrain.evaluateRedFast(board, this.weights);
          board.undoMove();
          return {
            move: bm, scoreCp: redSc * board.turn, scoreRedCp: redSc,
            depth: maxDepth, nodes: 1, elapsedMs: Math.round(performance.now() - start),
            pv: [bm], leafFeatures: phi, leafScoreRed: redSc, fromBook: true,
          };
        }
      }

      this.nodes = 0;
      this.killers = Array.from({ length: 32 }, () => [null, null]);
      this.deadline = 0;

      let bestMove = legal[0], bestScore = 0, bestPv = [bestMove], completedDepth = 0;
      const useRootSampling = (exploreTemp > 0 || evalNoise > 0 || blunderRate > 0) && legal.length > 1;
      const searchBoard = board.clone();

      if (useRootSampling) {
        let rootScores = [];
        const targetDepth = Math.max(1, maxDepth);
        for (let d = 1; d <= targetDepth; d++) {
          if (d >= 2 && timeLimitMs > 0) this.deadline = start + timeLimitMs;
          const curScores = [];
          try {
            for (const m of legal) {
              searchBoard.makeMove(m);
              const [sc, pv] = this._negamax(searchBoard, d - 1, -INF, INF, 1, true);
              searchBoard.undoMove();
              curScores.push([m, -sc, [m, ...pv]]);
            }
            rootScores = curScores;
            completedDepth = d;
          } catch (e) {
            if (e.message !== "TIMEOUT") throw e;
            break;
          }
          if (timeLimitMs > 0 && performance.now() - start >= timeLimitMs * 0.65) break;
        }

        if (rootScores.length) {
          rootScores.sort((a, b) => b[1] - a[1]);
          let picked;
          if (blunderRate > 0 && Math.random() < blunderRate && rootScores.length > 2) {
            const subPool = rootScores.slice(1, Math.min(10, rootScores.length));
            const safePool = subPool.filter((it) => it[1] > -MATE_SCORE + 50);
            const pool = safePool.length ? safePool : subPool;
            picked = pool[Math.floor(Math.random() * pool.length)];
          } else {
            const noisyItems = rootScores.map((item) => {
              const noise = evalNoise > 0 ? Math.round((Math.random() * 2 - 1) * evalNoise) : 0;
              return [item, item[1] + noise];
            });
            noisyItems.sort((a, b) => b[1] - a[1]);
            if (exploreTemp > 0) {
              const top = noisyItems.slice(0, Math.min(6, noisyItems.length));
              const maxS = top[0][1];
              const probs = top.map((it) => Math.exp(Math.max(-20, (it[1] - maxS) / Math.max(1, exploreTemp))));
              const sumP = probs.reduce((a, b) => a + b, 0);
              let r = Math.random() * sumP;
              picked = top[0][0];
              for (let i = 0; i < top.length; i++) {
                r -= probs[i];
                if (r <= 0) { picked = top[i][0]; break; }
              }
            } else {
              picked = noisyItems[0][0];
            }
          }
          [bestMove, bestScore, bestPv] = picked;
        }
      } else {
        for (let d = 1; d <= maxDepth; d++) {
          if (d >= 2 && timeLimitMs > 0) this.deadline = start + timeLimitMs;
          try {
            const [sc, pv] = this._negamax(searchBoard, d, -INF, INF, 0, true);
            if (pv && pv.length) { bestMove = pv[0]; bestScore = sc; bestPv = pv; }
            completedDepth = d;
            if (Math.abs(bestScore) >= MATE_SCORE - 50) break;
          } catch (e) {
            if (e.message !== "TIMEOUT") throw e;
            break;
          }
          if (timeLimitMs > 0 && performance.now() - start >= timeLimitMs * 0.65) break;
        }
      }

      let applied = 0;
      for (const pm of bestPv) {
        const leg = board.generateLegalMoves();
        if (leg.some((x) => x[0] === pm[0] && x[1] === pm[1])) {
          board.makeMove(pm);
          applied++;
        } else break;
      }
      const leafFeatures = BotBrain.extractFeatures(board);
      const leafScoreRed = BotBrain.evaluateRedFast(board, this.weights);
      for (let i = 0; i < applied; i++) board.undoMove();

      return {
        move: bestMove,
        scoreCp: bestScore,
        scoreRedCp: bestScore * board.turn,
        depth: completedDepth,
        nodes: this.nodes,
        elapsedMs: Math.round(performance.now() - start),
        pv: bestPv,
        leafFeatures,
        leafScoreRed,
        fromBook: false,
      };
    }
  }

  // Local Session + Self-Play Trainer mimicking the exact REST API responses
  class LocalXiangqiBackend {
    constructor() {
      this.brain = new BotBrain();
      this.ai = new XiangqiAI(this.brain);
      this.board = new XiangqiBoard();
      this.gameMode = "bot"; // "bot" or "pvp"
      this.humanColor = RED;
      this.botLevel = DEFAULT_BOT_LEVEL;
      this.searchDepth = getBotLevel(this.botLevel).depth;
      this.learnFromHuman = true;
      this._loadSettings();
      this.moveHistory = [];
      this.evalRedCp = 0;
      this.resignedWinner = null;
      this.learnedThisGame = false;
      this.lastLearningReport = null;
      this.traceFeatures = [];
      this.traceScoresRed = [];
      this.openingMoves = [];

      // Training telemetry
      this.training = {
        is_training: false,
        target_games: 0,
        completed_games: 0,
        search_depth: 2,
        current_ply: 0,
        current_fen: START_FEN,
        last_td_error: 0,
        last_arena_score: null,
        recent_logs: [],
      };
      this.stopRequested = false;
      this.checkpointWeights = defaultWeights();
    }

    _normalizeGameMode(mode) {
      const s = String(mode || "").trim().toLowerCase();
      return s === "pvp" || s === "2p" || s === "two_player" || s === "human" ? "pvp" : "bot";
    }

    _loadSettings() {
      try {
        const raw = global.localStorage.getItem(SETTINGS_STORAGE_KEY);
        if (!raw) return;
        const s = JSON.parse(raw);
        if (s.gameMode !== undefined) {
          this.gameMode = this._normalizeGameMode(s.gameMode);
        }
        if (s.botLevel !== undefined) {
          const cfg = getBotLevel(s.botLevel);
          this.botLevel = cfg.id;
          this.searchDepth = cfg.depth;
        }
        if (s.searchDepth !== undefined) {
          this.searchDepth = Math.max(1, Math.min(5, Number(s.searchDepth)));
        }
        if (s.learnFromHuman !== undefined) {
          this.learnFromHuman = Boolean(s.learnFromHuman);
        }
      } catch (_) {}
    }

    _saveSettings() {
      try {
        global.localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify({
          gameMode: this.gameMode,
          botLevel: this.botLevel,
          searchDepth: this.searchDepth,
          learnFromHuman: this.learnFromHuman,
        }));
      } catch (_) {}
    }

    setBotLevel(levelKey, depthOverride = undefined) {
      const cfg = getBotLevel(levelKey);
      this.botLevel = cfg.id;
      this.searchDepth = depthOverride !== undefined && depthOverride !== null
        ? Math.max(1, Math.min(5, Number(depthOverride)))
        : cfg.depth;
      this._saveSettings();
    }

    _logTrain(msg) {
      this.training.recent_logs.push(msg);
      if (this.training.recent_logs.length > 25) {
        this.training.recent_logs = this.training.recent_logs.slice(-25);
      }
    }

    _currentResult() {
      return this.resignedWinner !== null ? this.resignedWinner : this.board.gameResult();
    }

    _maybeLearnHumanGame(res) {
      if (this.gameMode === "pvp") return;
      if (res === null || this.learnedThisGame || !this.learnFromHuman) return;
      this.learnedThisGame = true;
      const botColor = -this.humanColor;
      const tdErr = this.traceFeatures.length
        ? this.brain.tdLeafUpdate(this.traceFeatures, this.traceScoresRed, res, 0.55, 0.75)
        : 0;
      if (this.openingMoves.length) this.brain.recordOpeningExperience(this.openingMoves, res, 16);

      this.brain.humanGames++;
      const botWon = (res > 0.3 && botColor === RED) || (res < -0.3 && botColor === BLACK);
      const botLost = (res > 0.3 && botColor === BLACK) || (res < -0.3 && botColor === RED);
      if (botWon) { this.brain.humanWins++; this.brain.elo += 14; this.brain.xp += 45; }
      else if (botLost) { this.brain.humanLosses++; this.brain.elo = Math.max(850, this.brain.elo - 6); this.brain.xp += 35; }
      else { this.brain.humanDraws++; this.brain.elo += 4; this.brain.xp += 25; }

      this.brain.eloHistory.push({
        step: this.brain.selfPlayGames + this.brain.humanGames,
        elo: Math.round(this.brain.elo * 10) / 10,
        xp: this.brain.xp,
      });
      this.brain.save();
      this.lastLearningReport = {
        outcome: res === RED ? "Đỏ thắng" : (res === BLACK ? "Đen thắng" : "Hòa"),
        td_error: Math.round(tdErr * 10000) / 10000,
        elo: Math.round(this.brain.elo * 10) / 10,
        xp: this.brain.xp,
      };
    }

    getState() {
      const res = this._currentResult();
      const legalMoves = res === null
        ? this.board.generateLegalMoves().map((m) => ({ from_sq: m[0], to_sq: m[1], uci: moveToUci(m) }))
        : [];
      return {
        board: this.board.board.slice(),
        fen: this.board.toFen(),
        turn: this.board.turn === RED ? "red" : "black",
        game_mode: this.gameMode,
        human_color: this.humanColor === RED ? "red" : "black",
        bot_level: this.botLevel,
        bot_level_info: getBotLevel(this.botLevel),
        bot_levels: BOT_LEVELS,
        search_depth: this.searchDepth,
        learn_from_human: this.learnFromHuman,
        in_check: { red: this.board.isInCheck(RED), black: this.board.isInCheck(BLACK) },
        game_result: res === RED ? "red" : (res === BLACK ? "black" : (res === 0 ? "draw" : null)),
        resigned: this.resignedWinner !== null,
        legal_moves: legalMoves,
        last_move: this.moveHistory.length ? this.moveHistory[this.moveHistory.length - 1] : null,
        move_history: this.moveHistory,
        eval_red_cp: this.evalRedCp,
        last_learning_report: this.lastLearningReport,
        bot: this.brain.getSummary(),
        training: { ...this.training, recent_logs: this.training.recent_logs.slice() },
      };
    }

    async handle(url, method, body) {
      if (url.endsWith("/api/state")) return this.getState();
      if (url.endsWith("/api/train/status")) {
        return { training: { ...this.training, recent_logs: this.training.recent_logs.slice() }, bot: this.brain.getSummary() };
      }
      if (url.endsWith("/api/new-game")) {
        this.board = new XiangqiBoard();
        if (body?.game_mode !== undefined && body?.game_mode !== null) {
          this.gameMode = this._normalizeGameMode(body.game_mode);
        }
        this.humanColor = String(body?.human_color || "red").toLowerCase() === "black" ? BLACK : RED;
        if (body?.bot_level !== undefined && body?.bot_level !== null) {
          this.setBotLevel(body.bot_level, body.depth);
        } else if (body?.depth !== undefined) {
          this.searchDepth = Math.max(1, Math.min(5, Number(body.depth)));
        }
        if (body?.learn_from_human !== undefined) this.learnFromHuman = Boolean(body.learn_from_human);
        this._saveSettings();
        this.moveHistory = [];
        this.evalRedCp = 0;
        this.resignedWinner = null;
        this.learnedThisGame = false;
        this.lastLearningReport = null;
        this.traceFeatures = [];
        this.traceScoresRed = [];
        this.openingMoves = [];
        return this.getState();
      }
      if (url.endsWith("/api/move")) {
        if (this._currentResult() !== null) throw new Error("Ván cờ đã kết thúc.");
        if (this.gameMode !== "pvp" && this.board.turn !== this.humanColor) throw new Error("Chưa tới lượt của bạn.");
        const move = body.uci ? uciToMove(body.uci) : [Number(body.from_sq), Number(body.to_sq)];
        const legal = this.board.generateLegalMoves();
        if (!legal.some((m) => m[0] === move[0] && m[1] === move[1])) throw new Error("Nước đi không hợp lệ.");

        const vi = this.board.formatMoveVi(move);
        const piece = this.board.board[move[0]];
        const captured = this.board.board[move[1]];
        const side = this.board.turn;
        const hkBefore = this.board.hashKey();

        this.board.makeMove(move);
        this.openingMoves.push([hkBefore, moveToUci(move)]);
        const staticRed = BotBrain.evaluateRedFast(this.board, this.brain.weights);
        this.evalRedCp = staticRed;
        this.traceFeatures.push(BotBrain.extractFeatures(this.board));
        this.traceScoresRed.push(staticRed);

        this.moveHistory.push({
          ply: this.moveHistory.length + 1, uci: moveToUci(move), vi,
          from_sq: move[0], to_sq: move[1], piece, captured,
          side: side === RED ? "red" : "black", eval_red_cp: staticRed, from_book: false,
        });
        this._maybeLearnHumanGame(this._currentResult());
        return this.getState();
      }
      if (url.endsWith("/api/bot-move")) {
        if (this._currentResult() !== null) throw new Error("Ván cờ đã kết thúc.");
        if (this.gameMode === "pvp") throw new Error("Đang ở chế độ đấu 2 người.");
        // Yield briefly so UI renders thinking indicator
        await new Promise((r) => setTimeout(r, 20));
        const cfg = getBotLevel(this.botLevel);
        const depthBudget = { 1: 300, 2: 700, 3: 1400, 4: 2600, 5: 4200 }[this.searchDepth] || 1400;
        const budget = this.searchDepth === cfg.depth ? Math.round(cfg.time_limit_sec * 1000) : depthBudget;
        const sr = this.ai.search(this.board, {
          maxDepth: this.searchDepth,
          timeLimitMs: budget,
          useBook: cfg.use_book,
          exploreTemp: cfg.explore_temp,
          qMaxPly: cfg.q_max_ply,
          evalNoise: cfg.eval_noise,
          blunderRate: cfg.blunder_rate,
        });
        if (!sr.move) {
          this._maybeLearnHumanGame(-this.board.turn);
          throw new Error("Bot hết nước đi.");
        }
        const move = sr.move;
        const vi = this.board.formatMoveVi(move);
        const piece = this.board.board[move[0]];
        const captured = this.board.board[move[1]];
        const side = this.board.turn;
        const hkBefore = this.board.hashKey();

        this.board.makeMove(move);
        this.openingMoves.push([hkBefore, moveToUci(move)]);
        if (sr.leafFeatures) {
          this.traceFeatures.push(sr.leafFeatures);
          this.traceScoresRed.push(sr.leafScoreRed);
        }
        this.evalRedCp = sr.scoreRedCp;
        this.moveHistory.push({
          ply: this.moveHistory.length + 1, uci: moveToUci(move), vi,
          from_sq: move[0], to_sq: move[1], piece, captured,
          side: side === RED ? "red" : "black", eval_red_cp: sr.scoreRedCp,
          nodes: sr.nodes, elapsed_ms: sr.elapsedMs, depth: sr.depth, from_book: sr.fromBook,
          bot_level: this.botLevel,
        });
        this._maybeLearnHumanGame(this._currentResult());
        return this.getState();
      }
      if (url.endsWith("/api/hint")) {
        const sr = this.ai.search(this.board, { maxDepth: Math.max(2, this.searchDepth), timeLimitMs: 900, useBook: true });
        if (!sr.move) return { error: "Không có nước đi hợp lệ." };
        return {
          from_sq: sr.move[0], to_sq: sr.move[1], uci: moveToUci(sr.move),
          vi: this.board.formatMoveVi(sr.move), score_red_cp: sr.scoreRedCp,
          depth: sr.depth, nodes: sr.nodes,
        };
      }
      if (url.endsWith("/api/undo")) {
        if (!this.moveHistory.length) throw new Error("Chưa có nước đi để hoàn tác.");
        const steps = this.gameMode === "pvp"
          ? 1
          : (this.board.turn === this.humanColor && this.moveHistory.length >= 2 ? 2 : 1);
        for (let i = 0; i < steps; i++) {
          if (this.moveHistory.length) {
            this.board.undoMove();
            this.moveHistory.pop();
            this.openingMoves.pop();
            this.traceFeatures.pop();
            this.traceScoresRed.pop();
          }
        }
        this.resignedWinner = null;
        this.learnedThisGame = false;
        this.evalRedCp = this.moveHistory.length ? this.moveHistory[this.moveHistory.length - 1].eval_red_cp : 0;
        return this.getState();
      }
      if (url.endsWith("/api/resign")) {
        if (this._currentResult() === null) {
          if (this.gameMode === "pvp") {
            this.resignedWinner = -this.board.turn;
          } else {
            this.resignedWinner = -this.humanColor;
            this._maybeLearnHumanGame(this.resignedWinner);
          }
        }
        return this.getState();
      }
      if (url.endsWith("/api/settings")) {
        if (body?.game_mode !== undefined && body?.game_mode !== null) {
          this.gameMode = this._normalizeGameMode(body.game_mode);
        }
        if (body?.bot_level !== undefined && body?.bot_level !== null) {
          this.setBotLevel(body.bot_level, body.depth);
        } else if (body?.depth !== undefined) {
          this.searchDepth = Math.max(1, Math.min(5, Number(body.depth)));
        }
        if (body?.learn_from_human !== undefined) this.learnFromHuman = Boolean(body.learn_from_human);
        this._saveSettings();
        return this.getState();
      }
      if (url.endsWith("/api/brain/reset")) {
        this.stopRequested = true;
        this.training.is_training = false;
        this.brain.reset(true);
        return this.getState();
      }
      if (url.endsWith("/api/train/start")) {
        if (!this.training.is_training) {
          this._startTraining(Number(body?.num_games || 16), Number(body?.depth || 2));
        }
        return { started: true, training: { ...this.training }, bot: this.brain.getSummary() };
      }
      if (url.endsWith("/api/train/stop")) {
        this.stopRequested = true;
        this._logTrain("Đang dừng huấn luyện...");
        return { training: { ...this.training }, bot: this.brain.getSummary() };
      }
      return this.getState();
    }

    async _startTraining(numGames, depth) {
      this.stopRequested = false;
      this.training.is_training = true;
      this.training.target_games = Math.max(1, Math.min(200, numGames));
      this.training.completed_games = 0;
      this.training.search_depth = Math.max(1, Math.min(3, depth));
      this.training.current_ply = 0;
      this._logTrain(`Bắt đầu tự đấu ${this.training.target_games} ván (độ sâu ${this.training.search_depth})...`);

      const yieldFrame = () => new Promise((r) => setTimeout(r, 0));

      for (let g = 0; g < this.training.target_games; g++) {
        if (this.stopRequested) break;
        const b = new XiangqiBoard();
        const ai = new XiangqiAI(this.brain);
        const leafFeatures = [];
        const leafScores = [];
        const openingMoves = [];
        let res = null;

        for (let ply = 0; ply < 90; ply++) {
          if (this.stopRequested) break;
          res = b.gameResult();
          if (res !== null) break;
          const exploreTemp = ply < 6 ? 90 : (ply < 12 ? 35 : 0);
          const sr = ai.search(b, {
            maxDepth: this.training.search_depth,
            timeLimitMs: this.training.search_depth <= 2 ? 320 : 700,
            useBook: false,
            exploreTemp,
          });
          if (!sr.move) { res = -b.turn; break; }
          if (sr.leafFeatures) {
            leafFeatures.push(sr.leafFeatures);
            leafScores.push(sr.leafScoreRed);
          }
          openingMoves.push([b.hashKey(), moveToUci(sr.move)]);
          b.makeMove(sr.move);
          this.training.current_ply = ply + 1;
          this.training.current_fen = b.toFen();
          if (ply % 3 === 0) await yieldFrame();
        }

        let outcomeRed = 0;
        if (res === null) {
          const ev = BotBrain.evaluateRedFast(b, this.brain.weights);
          outcomeRed = ev > 320 ? 0.75 : (ev < -320 ? -0.75 : 0);
        } else {
          outcomeRed = res;
        }

        const tdErr = this.brain.tdLeafUpdate(leafFeatures, leafScores, outcomeRed, 0.45, 0.7);
        this.brain.recordOpeningExperience(openingMoves, outcomeRed, 16);
        this.brain.selfPlayGames++;
        this.brain.xp += 18 + this.training.search_depth * 6;

        this.training.completed_games = g + 1;
        this.training.last_td_error = Math.round(tdErr * 10000) / 10000;
        const rTxt = outcomeRed > 0.3 ? "Đỏ thắng" : (outcomeRed < -0.3 ? "Đen thắng" : "Hòa");
        this._logTrain(`Ván ${g + 1}/${this.training.target_games}: ${rTxt} (${openingMoves.length} nước, TD-err=${tdErr.toFixed(3)})`);

        if ((g + 1) % 4 === 0 || g + 1 === this.training.target_games) {
          if (!this.stopRequested) {
            const ratio = this._runArena(2);
            this.training.last_arena_score = `${Math.round(ratio * 100)}% vs Chuẩn`;
            this._logTrain(`Đấu kiểm định: ${Math.round(ratio * 100)}% · Elo: ${Math.round(this.brain.elo * 10) / 10}`);
          }
          this.brain.save();
        }
        await yieldFrame();
      }

      this.brain.save();
      this.training.is_training = false;
      this._logTrain("Hoàn tất phiên tự học! Đã lưu não AI vào trình duyệt.");
    }

    _runArena(games = 2) {
      const curW = this.brain.weights.slice();
      const baseW = this.checkpointWeights.slice();
      const aiCur = new XiangqiAI(null);
      const aiBase = new XiangqiAI(null);
      let pts = 0;

      for (let g = 0; g < games; g++) {
        const curIsRed = g % 2 === 0;
        const b = new XiangqiBoard();
        let res = null;
        for (let ply = 0; ply < 76; ply++) {
          res = b.gameResult();
          if (res !== null) break;
          const isCurTurn = (b.turn === RED) === curIsRed;
          const eng = isCurTurn ? aiCur : aiBase;
          const w = isCurTurn ? curW : baseW;
          const sr = eng.search(b, {
            maxDepth: 2, timeLimitMs: 180, weights: w,
            useBook: isCurTurn, exploreTemp: ply < 2 ? 20 : 0,
          });
          if (!sr.move) { res = -b.turn; break; }
          b.makeMove(sr.move);
        }
        if (res === null) {
          const sc = BotBrain.evaluateRedFast(b, curW);
          if ((sc > 250 && curIsRed) || (sc < -250 && !curIsRed)) pts += 0.75;
          else if ((sc < -250 && curIsRed) || (sc > 250 && !curIsRed)) pts += 0.25;
          else pts += 0.5;
        } else if ((res === RED && curIsRed) || (res === BLACK && !curIsRed)) {
          pts += 1;
        } else if (res === 0) {
          pts += 0.5;
        }
      }

      const ratio = pts / Math.max(1, games);
      const expected = 1 / (1 + Math.pow(10, (1000 - this.brain.elo) / 400));
      let delta = 36 * (ratio - expected);
      if (ratio >= 0.5) delta = Math.max(delta, 6 * (ratio - 0.35));
      this.brain.elo = Math.max(850, Math.min(2600, this.brain.elo + delta));
      if (ratio >= 0.65) this.brain.xp += 35;
      this.brain.eloHistory.push({
        step: this.brain.selfPlayGames + this.brain.humanGames,
        elo: Math.round(this.brain.elo * 10) / 10,
        xp: this.brain.xp,
      });
      return ratio;
    }
  }

  global.LocalXiangqiBackend = LocalXiangqiBackend;
})(window);
