(() => {
  "use strict";

  const HANZI = {
    K: "帥", k: "將",
    A: "仕", a: "士",
    E: "相", e: "象",
    H: "傌", h: "馬",
    R: "俥", r: "車",
    C: "炮", c: "砲",
    P: "兵", p: "卒",
  };

  const FINISHER_FX_KEY = "ky_dao_ai_finisher_fx_v1";
  const PVP_SCORE_KEY = "ky_dao_ai_pvp_score_v1";
  const PVP_AUTO_FLIP_KEY = "ky_dao_ai_pvp_auto_flip_v1";
  const FINISHER_VIDEOS = {
    K: { src: "chess/cung.mp4", name: "Tướng" },
    A: { src: "chess/si.mp4", name: "Sĩ" },
    E: { src: "chess/tuong.mp4", name: "Tượng" },
    H: { src: "chess/ma.mp4", name: "Mã" },
    R: { src: "chess/ngua.mp4", name: "Xe" },
    C: { src: "chess/phao.mp4", name: "Pháo" },
    P: { src: "chess/chot.mp4", name: "Tốt" },
  };

  let state = null;
  let selectedSq = null;
  let hintMove = null;
  let flipped = false;
  let botBusy = false;
  let soundOn = true;
  let finisherFxOn = true;
  let finisherActive = false;
  let finisherDismiss = null;
  let captureImpactSq = null;
  let captureImpactTimer = null;
  let gameGeneration = 0;
  let scoredGameGen = -1;
  let pvpScore = { red: 0, draw: 0, black: 0 };
  let autoFlipPvP = false;
  let trainPoller = null;
  let audioCtx = null;
  let localBackend = null;

  try {
    const savedFx = window.localStorage.getItem(FINISHER_FX_KEY);
    if (savedFx !== null) finisherFxOn = savedFx !== "0";
    const savedAutoFlip = window.localStorage.getItem(PVP_AUTO_FLIP_KEY);
    if (savedAutoFlip !== null) autoFlipPvP = savedAutoFlip === "1";
    const savedPvpScore = window.localStorage.getItem(PVP_SCORE_KEY);
    if (savedPvpScore) {
      const parsed = JSON.parse(savedPvpScore);
      pvpScore = {
        red: Math.max(0, Number(parsed.red) || 0),
        draw: Math.max(0, Number(parsed.draw) || 0),
        black: Math.max(0, Number(parsed.black) || 0),
      };
    }
  } catch (_) {}

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  function isPvPMode() {
    return Boolean(state && state.game_mode === "pvp");
  }

  function savePvPScore() {
    try {
      window.localStorage.setItem(PVP_SCORE_KEY, JSON.stringify(pvpScore));
    } catch (_) {}
  }

  function recordPvPResult(result, gen) {
    if (!result || scoredGameGen === gen) return;
    scoredGameGen = gen;
    if (result === "red") pvpScore.red++;
    else if (result === "black") pvpScore.black++;
    else if (result === "draw") pvpScore.draw++;
    savePvPScore();
  }

  function renderFinisherToggle() {
    const btn = $("btn-skip-finisher-toggle");
    if (!btn) return;
    if (finisherFxOn) {
      btn.textContent = "🎬 Hiệu ứng kết liễu: Bật";
      btn.classList.remove("skip-active");
      btn.setAttribute("aria-pressed", "false");
    } else {
      btn.textContent = "⏭ Đang bỏ qua hiệu ứng kết liễu";
      btn.classList.add("skip-active");
      btn.setAttribute("aria-pressed", "true");
    }
  }

  function setFinisherFxEnabled(enabled) {
    finisherFxOn = Boolean(enabled);
    try {
      window.localStorage.setItem(FINISHER_FX_KEY, finisherFxOn ? "1" : "0");
    } catch (_) {}
    if (!finisherFxOn) dismissFinisher();
    renderFinisherToggle();
  }

  function playClack(type = "move") {
    if (!soundOn) return;
    try {
      if (!audioCtx) {
        const Ctx = window.AudioContext || window.webkitAudioContext;
        if (!Ctx) return;
        audioCtx = new Ctx();
      }
      if (audioCtx.state === "suspended") audioCtx.resume();
      const now = audioCtx.currentTime;
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = type === "capture" ? "triangle" : "sine";
      const freq = type === "capture" ? 165 : (type === "check" ? 420 : 250);
      osc.frequency.setValueAtTime(freq, now);
      osc.frequency.exponentialRampToValueAtTime(55, now + 0.08);
      gain.gain.setValueAtTime(type === "capture" ? 0.25 : 0.16, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.09);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start(now);
      osc.stop(now + 0.1);
    } catch (_) {}
  }

  async function detectBackend() {
    if (window.location.protocol === "file:" || window.location.hostname.endsWith("github.io")) {
      localBackend = new window.LocalXiangqiBackend();
      return;
    }
    try {
      const controller = new AbortController();
      const tid = setTimeout(() => controller.abort(), 900);
      const res = await fetch("api/state", { signal: controller.signal });
      clearTimeout(tid);
      if (!res.ok) throw new Error("No backend");
      const ct = res.headers.get("content-type") || "";
      if (!ct.includes("application/json")) throw new Error("Not JSON");
    } catch (_) {
      localBackend = new window.LocalXiangqiBackend();
    }
  }

  async function api(url, method = "GET", body = null) {
    if (localBackend) {
      return await localBackend.handle(url, method, body);
    }
    const cleanUrl = url.startsWith("/") ? url.slice(1) : url;
    const opts = { method, headers: {} };
    if (body !== null) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    const res = await fetch(cleanUrl, opts);
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Request failed");
    }
    return data;
  }

  function drawBoardSvg() {
    const svg = $("board-svg");
    const parts = [];
    const x = (c) => c * 100 + 50;
    const y = (r) => r * 100 + 50;

    // Outer frame border
    parts.push(`<rect x="44" y="44" width="812" height="912" fill="none" stroke="#4e3422" stroke-width="5"/>`);
    parts.push(`<rect x="50" y="50" width="800" height="900" fill="none" stroke="#4e3422" stroke-width="2"/>`);

    // Horizontal lines (rows 0..9)
    for (let r = 0; r < 10; r++) {
      parts.push(`<line x1="${x(0)}" y1="${y(r)}" x2="${x(8)}" y2="${y(r)}" stroke="#4e3422" stroke-width="2"/>`);
    }

    // Vertical lines (outer edges continuous, inner cols split at river)
    for (let c = 0; c < 9; c++) {
      if (c === 0 || c === 8) {
        parts.push(`<line x1="${x(c)}" y1="${y(0)}" x2="${x(c)}" y2="${y(9)}" stroke="#4e3422" stroke-width="2"/>`);
      } else {
        parts.push(`<line x1="${x(c)}" y1="${y(0)}" x2="${x(c)}" y2="${y(4)}" stroke="#4e3422" stroke-width="2"/>`);
        parts.push(`<line x1="${x(c)}" y1="${y(5)}" x2="${x(c)}" y2="${y(9)}" stroke="#4e3422" stroke-width="2"/>`);
      }
    }

    // Palace diagonals
    parts.push(`<line x1="${x(3)}" y1="${y(0)}" x2="${x(5)}" y2="${y(2)}" stroke="#4e3422" stroke-width="2"/>`);
    parts.push(`<line x1="${x(5)}" y1="${y(0)}" x2="${x(3)}" y2="${y(2)}" stroke="#4e3422" stroke-width="2"/>`);
    parts.push(`<line x1="${x(3)}" y1="${y(7)}" x2="${x(5)}" y2="${y(9)}" stroke="#4e3422" stroke-width="2"/>`);
    parts.push(`<line x1="${x(5)}" y1="${y(7)}" x2="${x(3)}" y2="${y(9)}" stroke="#4e3422" stroke-width="2"/>`);

    // Corner cross markers at cannon & pawn points
    const markers = [
      [2, 1], [2, 7], [7, 1], [7, 7],
      [3, 0], [3, 2], [3, 4], [3, 6], [3, 8],
      [6, 0], [6, 2], [6, 4], [6, 6], [6, 8],
    ];
    for (const [r, c] of markers) {
      const cx = x(c), cy = y(r);
      const d = 8, len = 14;
      const sides = [];
      if (c > 0) sides.push(-1);
      if (c < 8) sides.push(1);
      for (const sx of sides) {
        for (const sy of [-1, 1]) {
          parts.push(`<path d="M ${cx + sx * d} ${cy + sy * (d + len)} L ${cx + sx * d} ${cy + sy * d} L ${cx + sx * (d + len)} ${cy + sy * d}" fill="none" stroke="#4e3422" stroke-width="2"/>`);
        }
      }
    }

    // River inscription
    parts.push(`
      <text x="240" y="516" text-anchor="middle" font-size="44" font-family="KaiTi, STKaiti, serif" fill="#4e3422" opacity="0.72" font-weight="700">楚 河</text>
      <text x="660" y="516" text-anchor="middle" font-size="44" font-family="KaiTi, STKaiti, serif" fill="#4e3422" opacity="0.72" font-weight="700">漢 界</text>
    `);

    svg.innerHTML = parts.join("");
  }

  function renderBoard() {
    if (!state) return;
    const layer = $("board-layer");
    layer.innerHTML = "";

    const legalFromSelected = new Map();
    if (selectedSq !== null) {
      for (const lm of state.legal_moves) {
        if (lm.from_sq === selectedSq) {
          legalFromSelected.set(lm.to_sq, lm);
        }
      }
    }

    const lastFrom = state.last_move ? state.last_move.from_sq : -1;
    const lastTo = state.last_move ? state.last_move.to_sq : -1;

    for (let sq = 0; sq < 90; sq++) {
      const r = Math.floor(sq / 9);
      const c = sq % 9;
      const vr = flipped ? 9 - r : r;
      const vc = flipped ? 8 - c : c;

      const cell = document.createElement("div");
      cell.className = "board-cell";
      cell.style.left = `${(vc / 9) * 100}%`;
      cell.style.top = `${(vr / 10) * 100}%`;
      cell.dataset.sq = String(sq);

      if (sq === selectedSq) cell.classList.add("selected");
      if (sq === lastFrom) cell.classList.add("last-from");
      if (sq === lastTo) cell.classList.add("last-to");
      if (sq === captureImpactSq) cell.classList.add("capture-impact");
      if (hintMove && (sq === hintMove.from_sq || sq === hintMove.to_sq)) {
        cell.classList.add("hint-cell");
      }

      const p = state.board[sq];
      const isTarget = legalFromSelected.has(sq);

      if (p) {
        const isRed = p === p.toUpperCase();
        const pieceEl = document.createElement("div");
        pieceEl.className = `piece ${isRed ? "red" : "black"}`;
        pieceEl.textContent = HANZI[p] || p;

        if ((p === "K" && state.in_check.red) || (p === "k" && state.in_check.black)) {
          pieceEl.classList.add("in-check");
        }
        cell.appendChild(pieceEl);

        if (isTarget) {
          const ring = document.createElement("div");
          ring.className = "capture-ring";
          cell.appendChild(ring);
        }
      } else if (isTarget) {
        const dot = document.createElement("div");
        dot.className = "legal-dot";
        cell.appendChild(dot);
      }

      cell.addEventListener("click", () => onSquareClick(sq));
      layer.appendChild(cell);
    }
  }

  function triggerCaptureImpact(sq) {
    if (sq === null || sq === undefined || sq < 0) return;
    captureImpactSq = sq;
    if (captureImpactTimer) clearTimeout(captureImpactTimer);
    captureImpactTimer = setTimeout(() => {
      captureImpactSq = null;
      captureImpactTimer = null;
    }, 650);
  }

  function resolveFinisherEvent(curState, lastMove, capturedPiece, attackerPiece) {
    if (!curState) return null;
    if (!curState.resigned && (curState.game_result === "red" || curState.game_result === "black")) {
      const defeatedKing = curState.game_result === "red" ? "k" : "K";
      return {
        piece: defeatedKing,
        attacker: attackerPiece || (lastMove && lastMove.piece) || "",
        moveVi: (lastMove && lastMove.vi) || "",
        toSq: lastMove ? lastMove.to_sq : -1,
        isCheckmate: true,
      };
    }
    if (capturedPiece) {
      return {
        piece: capturedPiece,
        attacker: attackerPiece || (lastMove && lastMove.piece) || "",
        moveVi: (lastMove && lastMove.vi) || "",
        toSq: lastMove ? lastMove.to_sq : -1,
        isCheckmate: false,
      };
    }
    return null;
  }

  function dismissFinisher() {
    if (typeof finisherDismiss === "function") {
      finisherDismiss();
    }
  }

  function playFinisherEffect(info) {
    if (!info || !finisherFxOn) return Promise.resolve();
    const type = info.piece.toUpperCase();
    const meta = FINISHER_VIDEOS[type];
    if (!meta) return Promise.resolve();

    dismissFinisher();

    return new Promise((resolve) => {
      finisherActive = true;
      const overlay = $("finisher-overlay");
      const stage = $("finisher-stage");
      const emblem = $("finisher-emblem");
      const titleEl = $("finisher-title");
      const subEl = $("finisher-subtitle");
      const video = $("finisher-video");
      const fill = $("finisher-progress-fill");

      const victimIsRed = info.piece === info.piece.toUpperCase();
      const victimSideVi = victimIsRed ? "Đỏ" : "Đen";
      emblem.textContent = HANZI[info.piece] || info.piece;
      emblem.className = `finisher-emblem ${victimIsRed ? "red" : "black"}`;
      stage.classList.toggle("checkmate", Boolean(info.isCheckmate));

      if (info.isCheckmate) {
        titleEl.textContent = `Chiếu bí · Tướng ${victimSideVi} thất thủ!`;
      } else {
        titleEl.textContent = `${meta.name} ${victimSideVi} bị kết liễu!`;
      }

      const attackerHanzi = info.attacker ? (HANZI[info.attacker] || info.attacker) : "";
      const victimHanzi = HANZI[info.piece] || info.piece;
      subEl.textContent = info.moveVi
        ? `${info.moveVi}${attackerHanzi ? ` · ${attackerHanzi} kết liễu ${victimHanzi}` : ""}`
        : `${attackerHanzi ? `${attackerHanzi} kết liễu ${victimHanzi}` : "Đòn kết liễu"}`;

      fill.style.width = "0%";

      let done = false;
      let rafId = null;
      let safetyTimer = null;
      let startDelayTimer = null;

      const finish = () => {
        if (done) return;
        done = true;
        finisherActive = false;
        finisherDismiss = null;
        if (startDelayTimer) clearTimeout(startDelayTimer);
        if (safetyTimer) clearTimeout(safetyTimer);
        if (rafId) cancelAnimationFrame(rafId);

        video.onended = null;
        video.onerror = null;
        try {
          video.pause();
          video.currentTime = 0;
        } catch (_) {}

        overlay.classList.remove("visible");
        setTimeout(() => {
          if (!finisherActive) overlay.classList.add("hidden");
          resolve();
        }, 200);
      };

      finisherDismiss = finish;

      const updateProgress = () => {
        if (done) return;
        if (video.duration && Number.isFinite(video.duration) && video.duration > 0) {
          const pct = Math.min(100, Math.max(0, (video.currentTime / video.duration) * 100));
          fill.style.width = `${pct.toFixed(1)}%`;
        }
        rafId = requestAnimationFrame(updateProgress);
      };

      // Brief 140ms pause so the player sees the piece strike on the board before the cinematic pops up
      startDelayTimer = setTimeout(() => {
        if (done) return;
        overlay.classList.remove("hidden");
        requestAnimationFrame(() => {
          if (!done) overlay.classList.add("visible");
        });

        video.src = meta.src;
        video.currentTime = 0;
        video.muted = !soundOn;
        video.volume = 0.85;
        video.onended = finish;
        video.onerror = finish;

        safetyTimer = setTimeout(finish, 9500);
        rafId = requestAnimationFrame(updateProgress);

        const p = video.play();
        if (p && typeof p.catch === "function") {
          p.catch(() => {
            if (done) return;
            // Fallback to muted playback if browser blocks unmuted autoplay
            video.muted = true;
            const retry = video.play();
            if (retry && typeof retry.catch === "function") {
              retry.catch(finish);
            }
          });
        }
      }, 140);
    });
  }

  async function onSquareClick(sq) {
    if (!state || botBusy || finisherActive || state.game_result !== null) return;
    const pvp = isPvPMode();
    if (!pvp && state.turn !== state.human_color) return;

    const activeColor = pvp ? state.turn : state.human_color;
    const p = state.board[sq];
    const isOwnPiece =
      p && ((activeColor === "red" && p === p.toUpperCase()) || (activeColor === "black" && p === p.toLowerCase()));

    // Check if clicking a legal destination for currently selected piece
    if (selectedSq !== null) {
      const match = state.legal_moves.find((m) => m.from_sq === selectedSq && m.to_sq === sq);
      if (match) {
        await submitHumanMove(match.from_sq, match.to_sq);
        return;
      }
    }

    if (isOwnPiece) {
      selectedSq = selectedSq === sq ? null : sq;
      renderBoard();
    } else {
      selectedSq = null;
      renderBoard();
    }
  }

  async function submitHumanMove(fromSq, toSq) {
    const gen = gameGeneration;
    const capturedPiece = state.board[toSq] || "";
    const attackerPiece = state.board[fromSq] || "";
    const captured = Boolean(capturedPiece);
    selectedSq = null;
    hintMove = null;
    try {
      state = await api("/api/move", "POST", { from_sq: fromSq, to_sq: toSq });
      const lm = state.last_move;
      const finisherInfo = resolveFinisherEvent(state, lm, capturedPiece, attackerPiece);
      if (finisherFxOn && (captured || (finisherInfo && finisherInfo.isCheckmate))) {
        triggerCaptureImpact(toSq);
      }
      if (!finisherInfo || !finisherFxOn) {
        playClack(state.in_check.red || state.in_check.black ? "check" : (captured ? "capture" : "move"));
      }
      if (isPvPMode() && state.game_result !== null) {
        recordPvPResult(state.game_result, gen);
      }
      renderAll();

      if (finisherInfo && finisherFxOn) {
        await playFinisherEffect(finisherInfo);
      }

      if (gen !== gameGeneration) return;
      if (isPvPMode()) {
        if (autoFlipPvP && state.game_result === null) {
          flipped = state.turn === "black";
          renderBoard();
          renderPlayerBanners();
        }
      } else if (state.game_result === null && state.turn !== state.human_color) {
        await triggerBotMove();
      }
    } catch (err) {
      alert(err.message);
    }
  }

  async function triggerBotMove() {
    if (botBusy || !state || isPvPMode() || state.game_result !== null) return;
    botBusy = true;
    renderModeUI();
    renderBotLevelSelector();
    renderPlayerBanners();
    const lvlName = state.bot_level_info ? state.bot_level_info.name : "AI";
    $("engine-telemetry").textContent = `Bot (${lvlName}) đang tính nước đi...`;
    let finisherInfo = null;
    try {
      state = await api("/api/bot-move", "POST", {});
      const lm = state.last_move;
      const cap = lm && lm.captured;
      finisherInfo = resolveFinisherEvent(state, lm, cap || "", (lm && lm.piece) || "");
      if (finisherFxOn && (cap || (finisherInfo && finisherInfo.isCheckmate))) {
        triggerCaptureImpact(lm ? lm.to_sq : -1);
      }
      if (!finisherInfo || !finisherFxOn) {
        playClack(state.in_check.red || state.in_check.black ? "check" : (cap ? "capture" : "move"));
      }
    } catch (err) {
      console.error(err);
    } finally {
      botBusy = false;
      renderAll();
    }
    if (finisherInfo && finisherFxOn) {
      await playFinisherEffect(finisherInfo);
    }
  }

  function renderEvalBar() {
    if (!state) return;
    const cp = state.eval_red_cp || 0;
    // Map centipawns via tanh to [5%, 95%] Red height
    const redProb = 0.5 + 0.45 * Math.tanh(cp / 450);
    const blackPct = Math.round((1 - redProb) * 100);
    $("eval-fill-black").style.height = `${blackPct}%`;
    const pawns = (cp / 100).toFixed(1);
    $("eval-label-top").textContent = cp > 0 ? `+${pawns}` : pawns;
  }

  function renderPlayerBanners() {
    if (!state) return;
    const pvp = isPvPMode();
    // Visual top corresponds to Black unless flipped
    const topIsRed = flipped;
    const topSide = topIsRed ? "red" : "black";
    const botSide = topIsRed ? "black" : "red";

    $("top-side-dot").className = `side-dot ${topSide}-dot`;
    $("bottom-side-dot").className = `side-dot ${botSide}-dot`;

    const topTurn = state.turn === topSide;
    const topPill = $("top-turn-pill");
    const botPill = $("bottom-turn-pill");

    if (pvp) {
      $("top-player-name").textContent = topSide === "red" ? "Người chơi 1 (Đỏ)" : "Người chơi 2 (Đen)";
      $("bottom-player-name").textContent = botSide === "red" ? "Người chơi 1 (Đỏ)" : "Người chơi 2 (Đen)";

      if (state.game_result !== null) {
        topPill.className = "turn-pill";
        botPill.className = "turn-pill";
        topPill.textContent = "Kết thúc";
        botPill.textContent = "Kết thúc";
        return;
      }

      if (topTurn) {
        topPill.className = "turn-pill active";
        topPill.textContent = topSide === "red" ? "Lượt Đỏ" : "Lượt Đen";
        botPill.className = "turn-pill";
        botPill.textContent = "Đang chờ";
      } else {
        botPill.className = "turn-pill active";
        botPill.textContent = botSide === "red" ? "Lượt Đỏ" : "Lượt Đen";
        topPill.className = "turn-pill";
        topPill.textContent = "Đang chờ";
      }
      return;
    }

    const humanIsRed = state.human_color === "red";
    const topIsHuman = (topIsRed && humanIsRed) || (!topIsRed && !humanIsRed);
    const lvl = state.bot_level_info;
    const botLabel = lvl
      ? `Bot AI · ${lvl.icon} ${lvl.name} (~${lvl.elo})`
      : `Bot AI · ${state.bot.title}`;

    $("top-player-name").textContent = topIsHuman
      ? `Bạn (${topSide === "red" ? "Đỏ" : "Đen"})`
      : `${botLabel} (${topSide === "red" ? "Đỏ" : "Đen"})`;
    $("bottom-player-name").textContent = !topIsHuman
      ? `Bạn (${botSide === "red" ? "Đỏ" : "Đen"})`
      : `${botLabel} (${botSide === "red" ? "Đỏ" : "Đen"})`;

    if (state.game_result !== null) {
      topPill.className = "turn-pill";
      botPill.className = "turn-pill";
      topPill.textContent = "Kết thúc";
      botPill.textContent = "Kết thúc";
      return;
    }

    if (topTurn) {
      topPill.className = botBusy && !topIsHuman ? "turn-pill thinking" : "turn-pill active";
      topPill.textContent = botBusy && !topIsHuman ? "Đang suy nghĩ..." : "Tới lượt";
      botPill.className = "turn-pill";
      botPill.textContent = "Đang chờ";
    } else {
      botPill.className = botBusy && topIsHuman ? "turn-pill thinking" : "turn-pill active";
      botPill.textContent = botBusy && topIsHuman ? "Đang suy nghĩ..." : "Tới lượt";
      topPill.className = "turn-pill";
      topPill.textContent = "Đang chờ";
    }
  }

  function renderMoveHistory() {
    if (!state) return;
    const list = $("move-list");
    const moves = state.move_history || [];
    const pvp = isPvPMode();
    if (!moves.length) {
      list.innerHTML = `<div class="empty-hint">Chưa có nước đi nào. Chọn quân Đỏ để khai cuộc!</div>`;
      $("engine-telemetry").textContent = pvp ? "Chế độ 2 người · Lượt Đỏ" : "Sẵn sàng";
      return;
    }

    const rows = [];
    for (let i = 0; i < moves.length; i += 2) {
      const m1 = moves[i];
      const m2 = moves[i + 1];
      const round = Math.floor(i / 2) + 1;
      rows.push(`
        <div class="move-row">
          <span class="move-num">${round}.</span>
          <span class="${m1.side === "red" ? "move-red" : "move-black"}">${m1.vi}</span>
          <span class="${m2 ? (m2.side === "red" ? "move-red" : "move-black") : ""}">${m2 ? m2.vi : ""}</span>
        </div>
      `);
    }
    list.innerHTML = rows.join("");
    list.scrollTop = list.scrollHeight;

    if (pvp) {
      if (!hintMove) {
        const turnVi = state.game_result !== null
          ? "Kết thúc"
          : (state.turn === "red" ? "Lượt Đỏ" : "Lượt Đen");
        $("engine-telemetry").textContent = `2 người · ${moves.length} nước · ${turnVi}`;
      }
      return;
    }

    // Show latest bot move telemetry
    for (let i = moves.length - 1; i >= 0; i--) {
      if (moves[i].nodes !== undefined) {
        const bm = moves[i];
        $("engine-telemetry").textContent = bm.from_book
          ? `Sách khai cuộc (${bm.elapsed_ms}ms)`
          : `Độ sâu ${bm.depth} · ${bm.nodes.toLocaleString()} nút · ${bm.elapsed_ms}ms`;
        break;
      }
    }
  }

  function renderGameBanner() {
    if (!state) return;
    const banner = $("game-banner");
    if (state.game_result === null) {
      banner.classList.add("hidden");
      return;
    }
    banner.classList.remove("hidden");
    const pvp = isPvPMode();
    const winnerText =
      state.game_result === "red"
        ? (pvp ? "Người chơi 1 (Đỏ) chiến thắng!" : "Phe Đỏ chiến thắng!")
        : state.game_result === "black"
        ? (pvp ? "Người chơi 2 (Đen) chiến thắng!" : "Phe Đen chiến thắng!")
        : "Ván cờ Hòa!";
    const resignHtml = pvp && state.resigned
      ? `<br><small>Đối phương đã xin thua.</small>`
      : "";
    const lr = !pvp ? state.last_learning_report : null;
    const learnHtml = lr
      ? `<br><small>🧠 Bot đã rút kinh nghiệm từ ván này (TD-err: ${lr.td_error}, Elo mới: ${lr.elo}, XP: ${lr.xp})</small>`
      : "";
    banner.innerHTML = `<strong>${winnerText}</strong>${resignHtml}${learnHtml}`;
  }

  function renderBotStats(bot) {
    if (!bot) return;
    $("hdr-level").textContent = bot.title;
    $("hdr-elo").textContent = Math.round(bot.elo);
    $("card-level-title").textContent = bot.title;
    $("card-elo").textContent = Math.round(bot.elo);
    $("card-self-games").textContent = bot.self_play_games;
    $("card-book-size").textContent = bot.opening_positions;
    $("rec-w").textContent = `${bot.human_wins}T`;
    $("rec-d").textContent = `${bot.human_draws}H`;
    $("rec-l").textContent = `${bot.human_losses}B`;

    const span = Math.max(1, bot.next_xp - bot.floor_xp);
    const pct = Math.min(100, Math.max(0, Math.round(((bot.xp - bot.floor_xp) / span) * 100)));
    $("xp-bar-fill").style.width = `${pct}%`;
    $("xp-cur").textContent = bot.xp;
    $("xp-next").textContent = `Cấp kế: ${bot.next_xp} XP`;

    // Material grid
    const matGrid = $("material-grid");
    matGrid.innerHTML = Object.entries(bot.material_weights || {})
      .map(([name, val]) => `<div class="mat-chip"><span>${name}</span><strong>${val}</strong></div>`)
      .join("");

    // Positional weights
    const posList = $("positional-list");
    posList.innerHTML = (bot.positional_weights || [])
      .map((item) => `<div class="pos-item"><span>${item.name}</span><strong>${item.value}</strong></div>`)
      .join("");

    renderEloChart(bot.elo_history || []);
    renderPstHeatmap(bot.pst_maps || {});
  }

  function renderEloChart(history) {
    const svg = $("elo-chart");
    if (!history.length) {
      svg.innerHTML = "";
      return;
    }
    const W = 360, H = 110, pad = 16;
    const elos = history.map((h) => h.elo);
    const minE = Math.min(...elos, 950) - 10;
    const maxE = Math.max(...elos, 1050) + 10;
    const range = Math.max(20, maxE - minE);

    const pts = history.map((h, i) => {
      const px = history.length === 1 ? W / 2 : pad + (i / (history.length - 1)) * (W - pad * 2);
      const py = H - pad - ((h.elo - minE) / range) * (H - pad * 2);
      return `${px.toFixed(1)},${py.toFixed(1)}`;
    });

    svg.innerHTML = `
      <line x1="${pad}" y1="${H - pad}" x2="${W - pad}" y2="${H - pad}" stroke="#3c2e25" stroke-width="1"/>
      <polyline fill="none" stroke="#d4a656" stroke-width="2.5" points="${pts.join(" ")}"/>
      <text x="${pad}" y="13" fill="#b09f8f" font-size="10">Max: ${Math.round(Math.max(...elos))}</text>
      <text x="${W - pad}" y="13" text-anchor="end" fill="#f0c265" font-size="10">Hiện tại: ${Math.round(elos[elos.length - 1])}</text>
    `;
  }

  function renderPstHeatmap(pstMaps) {
    const key = $("pst-piece-select").value || "R";
    const info = pstMaps[key];
    const container = $("pst-heatmap");
    if (!info || !info.grid) {
      container.innerHTML = "";
      return;
    }
    const flat = info.grid.flat();
    const minV = Math.min(...flat, -10);
    const maxV = Math.max(...flat, 10);
    const span = Math.max(1, maxV - minV);

    container.innerHTML = flat
      .map((val) => {
        const norm = (val - minV) / span; // 0..1
        const r = Math.round(45 + norm * 175);
        const g = Math.round(35 + (1 - Math.abs(norm - 0.5) * 2) * 55 + norm * 30);
        const b = Math.round(35 + (1 - norm) * 65);
        return `<div class="hm-cell" style="background:rgb(${r},${g},${b})" title="${val}">${Math.round(val)}</div>`;
      })
      .join("");
  }

  function parseFenBoard(fen) {
    const rows = fen.split(" ")[0].split("/");
    const cells = [];
    for (const row of rows) {
      for (const ch of row) {
        if (/\d/.test(ch)) {
          for (let i = 0; i < Number(ch); i++) cells.push("");
        } else {
          cells.push(ch);
        }
      }
    }
    return cells;
  }

  function renderTraining(training) {
    if (!training) return;
    const active = training.is_training;
    $("hdr-train-dot").classList.toggle("hidden", !active);
    $("btn-train-start").disabled = active;
    $("btn-train-stop").disabled = !active;

    const badge = $("train-state-badge");
    badge.textContent = active ? "Đang tự đấu..." : "Đang nghỉ";
    badge.classList.toggle("active", active);

    const tgt = Math.max(1, training.target_games || 1);
    const pct = training.target_games ? Math.round((training.completed_games / tgt) * 100) : 0;
    $("train-bar-fill").style.width = `${pct}%`;
    $("train-progress-text").textContent = `${training.completed_games} / ${training.target_games} ván (nước ${training.current_ply})`;
    $("train-td-text").textContent = `TD-err: ${training.last_td_error}`;
    $("arena-badge").textContent = `Kiểm định: ${training.last_arena_score || "—"}`;

    if (training.recent_logs && training.recent_logs.length) {
      const logEl = $("train-log");
      logEl.innerHTML = training.recent_logs.map((l) => `<div class="log-line">${l}</div>`).join("");
      logEl.scrollTop = logEl.scrollHeight;
    }

    if (training.current_fen) {
      const cells = parseFenBoard(training.current_fen);
      const mb = $("mini-board");
      mb.innerHTML = cells
        .map((p) => {
          if (!p) return `<div class="mini-cell"></div>`;
          const cls = p === p.toUpperCase() ? "red" : "black";
          return `<div class="mini-cell"><div class="mini-piece ${cls}">${HANZI[p] || p}</div></div>`;
        })
        .join("");
    }

    if (active && !trainPoller) {
      trainPoller = setInterval(pollTrainingStatus, 900);
    } else if (!active && trainPoller) {
      clearInterval(trainPoller);
      trainPoller = null;
    }
  }

  async function pollTrainingStatus() {
    try {
      const data = await api("/api/train/status");
      if (state) {
        state.bot = data.bot;
        state.training = data.training;
      }
      renderBotStats(data.bot);
      renderTraining(data.training);
    } catch (_) {}
  }

  function renderBotLevelSelector() {
    if (!state || !Array.isArray(state.bot_levels)) return;
    const grid = $("bot-level-grid");
    const activeId = state.bot_level || "advanced";
    const info = state.bot_level_info || state.bot_levels.find((l) => l.id === activeId) || state.bot_levels[0];

    grid.innerHTML = state.bot_levels
      .map((lvl) => {
        const isActive = lvl.id === activeId;
        return `
          <button
            type="button"
            class="level-option tier-${lvl.level}${isActive ? " active" : ""}"
            data-level="${lvl.id}"
            role="radio"
            aria-checked="${isActive}"
            ${botBusy ? "disabled" : ""}
          >
            <span class="level-opt-title">${lvl.icon} ${lvl.name}</span>
            <span class="level-opt-meta">Cấp ${lvl.level} · ~${lvl.elo}</span>
          </button>
        `;
      })
      .join("");

    grid.querySelectorAll(".level-option").forEach((btn) => {
      btn.addEventListener("click", () => selectBotLevel(btn.dataset.level));
    });

    if (info) {
      $("selected-level-elo").textContent = `Cấp ${info.level} · ~${info.elo} Elo`;
      $("selected-level-desc").textContent = info.description;
      const isCustomDepth = state.search_depth !== info.depth;
      const depthChip = `Độ sâu ${state.search_depth}${isCustomDepth ? " (tùy chỉnh)" : ""}`;
      const bookChip = `Khai cuộc: ${info.use_book ? "Bật" : "Tắt"}`;
      const accChip = `Chính xác: ${info.accuracy_label}`;
      $("selected-level-specs").innerHTML = `
        <span class="level-spec-chip${isCustomDepth ? " custom" : ""}">${depthChip}</span>
        <span class="level-spec-chip">${bookChip}</span>
        <span class="level-spec-chip">${accChip}</span>
      `;
    }
  }

  async function selectBotLevel(levelId) {
    if (botBusy || !levelId) return;
    try {
      state = await api("/api/settings", "POST", { bot_level: levelId });
      renderAll();
    } catch (err) {
      console.error(err);
    }
  }

  function renderModeUI() {
    if (!state) return;
    const pvp = isPvPMode();

    const btnBot = $("btn-mode-bot");
    const btnPvp = $("btn-mode-pvp");
    if (btnBot && btnPvp) {
      btnBot.classList.toggle("active", !pvp);
      btnPvp.classList.toggle("active", pvp);
      btnBot.setAttribute("aria-selected", String(!pvp));
      btnPvp.setAttribute("aria-selected", String(pvp));
      btnBot.disabled = botBusy;
      btnPvp.disabled = botBusy;
    }

    $("bot-stats-card").classList.toggle("hidden", pvp);
    $("pvp-match-card").classList.toggle("hidden", !pvp);
    $("bot-level-selector").classList.toggle("hidden", pvp);
    $("bot-controls-row").classList.toggle("hidden", pvp);
    $("learn-human-row").classList.toggle("hidden", pvp);
    $("pvp-auto-flip-row").classList.toggle("hidden", !pvp);
    $("chk-auto-flip").checked = Boolean(autoFlipPvP);

    if (pvp) {
      $("btn-resign").textContent = state.turn === "red" ? "🏳 Đỏ thua" : "🏳 Đen thua";
      $("pvp-score-red").textContent = String(pvpScore.red);
      $("pvp-score-draw").textContent = String(pvpScore.draw);
      $("pvp-score-black").textContent = String(pvpScore.black);
      const summary = $("pvp-turn-summary");
      if (state.game_result === "red") {
        summary.innerHTML = `Kết quả: <strong>Người chơi 1 (Đỏ) thắng</strong>`;
      } else if (state.game_result === "black") {
        summary.innerHTML = `Kết quả: <strong>Người chơi 2 (Đen) thắng</strong>`;
      } else if (state.game_result === "draw") {
        summary.innerHTML = `Kết quả: <strong>Ván cờ Hòa</strong>`;
      } else {
        summary.innerHTML = `Lượt hiện tại: <strong>${state.turn === "red" ? "Người chơi 1 (Đỏ)" : "Người chơi 2 (Đen)"}</strong>`;
      }
    } else {
      $("btn-resign").textContent = "🏳 Xin thua";
    }

    renderFinisherToggle();
  }

  async function switchGameMode(targetMode) {
    if (botBusy || !state || state.game_mode === targetMode) return;
    gameGeneration++;
    scoredGameGen = -1;
    dismissFinisher();
    selectedSq = null;
    hintMove = null;

    const movesCount = (state.move_history || []).length;
    try {
      if (movesCount === 0 || state.game_result !== null) {
        const humanColor = $("select-side").value;
        const depth = Number($("select-depth").value);
        const learn = $("chk-learn-human").checked;
        const botLevel = state.bot_level || "advanced";
        flipped = targetMode === "bot" && humanColor === "black";
        state = await api("/api/new-game", "POST", {
          game_mode: targetMode,
          human_color: humanColor,
          bot_level: botLevel,
          depth,
          learn_from_human: learn,
        });
      } else {
        state = await api("/api/settings", "POST", { game_mode: targetMode });
        if (targetMode === "pvp" && autoFlipPvP) {
          flipped = state.turn === "black";
        }
      }
      renderAll();
      if (targetMode === "bot" && state.game_result === null && state.turn !== state.human_color) {
        await triggerBotMove();
      }
    } catch (err) {
      alert(err.message);
    }
  }

  function renderAll() {
    if (!state) return;
    $("select-side").value = state.human_color;
    $("select-depth").value = String(state.search_depth);
    $("chk-learn-human").checked = Boolean(state.learn_from_human);

    renderModeUI();
    renderBotLevelSelector();
    renderBoard();
    renderEvalBar();
    renderPlayerBanners();
    renderMoveHistory();
    renderGameBanner();
    renderBotStats(state.bot);
    renderTraining(state.training);
  }

  function bindEvents() {
    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        $(`tab-${btn.dataset.tab}`).classList.add("active");
      });
    });

    // Game mode switcher
    $("btn-mode-bot").addEventListener("click", () => switchGameMode("bot"));
    $("btn-mode-pvp").addEventListener("click", () => switchGameMode("pvp"));

    $("btn-pvp-reset-score").addEventListener("click", () => {
      pvpScore = { red: 0, draw: 0, black: 0 };
      savePvPScore();
      renderModeUI();
    });

    $("chk-auto-flip").addEventListener("change", () => {
      autoFlipPvP = $("chk-auto-flip").checked;
      try {
        window.localStorage.setItem(PVP_AUTO_FLIP_KEY, autoFlipPvP ? "1" : "0");
      } catch (_) {}
      if (isPvPMode() && autoFlipPvP && state && state.game_result === null) {
        flipped = state.turn === "black";
        renderBoard();
        renderPlayerBanners();
      }
    });

    $("btn-new-game").addEventListener("click", async () => {
      gameGeneration++;
      scoredGameGen = -1;
      dismissFinisher();
      const mode = state ? state.game_mode : "bot";
      const humanColor = $("select-side").value;
      const depth = Number($("select-depth").value);
      const learn = $("chk-learn-human").checked;
      const botLevel = state ? state.bot_level : "advanced";
      selectedSq = null;
      hintMove = null;
      flipped = mode === "bot" && humanColor === "black";
      state = await api("/api/new-game", "POST", {
        game_mode: mode,
        human_color: humanColor,
        bot_level: botLevel,
        depth,
        learn_from_human: learn,
      });
      renderAll();
      if (mode === "bot" && state.turn !== state.human_color) {
        await triggerBotMove();
      }
    });

    $("btn-undo").addEventListener("click", async () => {
      if (botBusy) return;
      gameGeneration++;
      scoredGameGen = -1;
      dismissFinisher();
      try {
        selectedSq = null;
        hintMove = null;
        state = await api("/api/undo", "POST", {});
        if (isPvPMode() && autoFlipPvP) {
          flipped = state.turn === "black";
        }
        renderAll();
      } catch (err) {
        alert(err.message);
      }
    });

    $("btn-hint").addEventListener("click", async () => {
      if (botBusy || !state || state.game_result !== null) return;
      $("engine-telemetry").textContent = "Đang tìm nước gợi ý...";
      const hint = await api("/api/hint", "POST", {});
      if (hint.error) {
        alert(hint.error);
        return;
      }
      hintMove = hint;
      const sidePrefix = isPvPMode() ? ` (${state.turn === "red" ? "Đỏ" : "Đen"})` : "";
      $("engine-telemetry").textContent = `Gợi ý${sidePrefix}: ${hint.vi} (điểm ${hint.score_red_cp > 0 ? "+" : ""}${hint.score_red_cp})`;
      renderBoard();
    });

    $("btn-flip").addEventListener("click", () => {
      flipped = !flipped;
      renderBoard();
      renderPlayerBanners();
    });

    $("btn-resign").addEventListener("click", async () => {
      if (botBusy || !state || state.game_result !== null) return;
      state = await api("/api/resign", "POST", {});
      if (isPvPMode() && state.game_result !== null) {
        recordPvPResult(state.game_result, gameGeneration);
      }
      renderAll();
    });

    $("btn-sound").addEventListener("click", () => {
      soundOn = !soundOn;
      $("btn-sound").textContent = soundOn ? "🔊 Âm: Bật" : "🔇 Âm: Tắt";
      const vid = $("finisher-video");
      if (vid) vid.muted = !soundOn;
    });

    $("btn-skip-finisher-toggle").addEventListener("click", () => {
      setFinisherFxEnabled(!finisherFxOn);
    });

    $("finisher-overlay").addEventListener("click", () => dismissFinisher());
    $("btn-finisher-skip").addEventListener("click", (e) => {
      e.stopPropagation();
      dismissFinisher();
    });
    $("btn-finisher-disable").addEventListener("click", (e) => {
      e.stopPropagation();
      setFinisherFxEnabled(false);
    });
    document.addEventListener("keydown", (e) => {
      if (finisherActive && (e.key === "Escape" || e.key === " " || e.key === "Enter")) {
        e.preventDefault();
        dismissFinisher();
      }
    });

    $("select-depth").addEventListener("change", async () => {
      state = await api("/api/settings", "POST", { depth: Number($("select-depth").value) });
      renderBotLevelSelector();
    });

    $("chk-learn-human").addEventListener("change", async () => {
      state = await api("/api/settings", "POST", { learn_from_human: $("chk-learn-human").checked });
    });

    $("pst-piece-select").addEventListener("change", () => {
      if (state && state.bot) renderPstHeatmap(state.bot.pst_maps);
    });

    $("btn-train-start").addEventListener("click", async () => {
      const numGames = Number($("train-games").value);
      const depth = Number($("train-depth").value);
      const res = await api("/api/train/start", "POST", { num_games: numGames, depth });
      if (state) {
        state.bot = res.bot;
        state.training = res.training;
      }
      renderBotStats(res.bot);
      renderTraining(res.training);
    });

    $("btn-train-stop").addEventListener("click", async () => {
      const res = await api("/api/train/stop", "POST", {});
      renderTraining(res.training);
    });

    $("btn-reset-brain").addEventListener("click", async () => {
      if (!confirm("Đặt lại toàn bộ trí nhớ, Elo và cấp độ của Bot về Cấp 1?")) return;
      state = await api("/api/brain/reset", "POST", {});
      renderAll();
    });
  }

  async function init() {
    drawBoardSvg();
    bindEvents();
    renderFinisherToggle();
    await detectBackend();
    state = await api("/api/state");
    if (isPvPMode()) {
      flipped = autoFlipPvP && state.turn === "black";
    } else {
      flipped = state.human_color === "black";
    }
    renderAll();
  }

  init();
})();
