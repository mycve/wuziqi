"use strict";

const get = (id) => document.getElementById(id);
const board = get("board");
const size = Number(board.dataset.size);
const files = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const middle = Math.floor(size / 2);
const center = middle * size + middle;
const points = [];
const restart = get("restart");
const undo = get("undo");
const scoreChart = get("score-chart");
const moveTime = get("move-time");
const searchThreads = get("search-threads");
const analysisMode = get("analysis-mode");
const analyze = get("analyze");
const number = new Intl.NumberFormat("zh-CN");
const percent = new Intl.NumberFormat("zh-CN", { style: "percent", maximumFractionDigits: 1 });
const signed = new Intl.NumberFormat("zh-CN", { minimumFractionDigits: 2, signDisplay: "exceptZero" });
const chartLeft = 40;
const chartRight = 15;
const opposite = (color) => color === "black" ? "white" : "black";
const colorText = (color) => color === "black" ? "黑" : "白";
const coordinate = (index) => files[index % size] + (Math.floor(index / size) + 1);

let game = { moves: [], turn: "black", status: "live", winning_cells: [], reply: null };
let human = "black";
let analysis = false;
let analysisPaused = false;
let analysisController = null;
let analysisReply = null;
let playController = null;
let valueLabel = null;
let defaultMoveTime = 1000;
let loading = true;
let request = null;
let error = "";
let focusCell = center;
let scorePly = null;

function drawScores() {
  const scores = game.scores;
  const hasMoves = (scores?.length ?? 0) > 1;
  scoreChart.hidden = !hasMoves;
  get("score-footer").hidden = !hasMoves;
  if (!hasMoves) {
    get("score-rate").textContent = "—";
    get("score-value").textContent = "";
    return;
  }
  const { width, height } = scoreChart.getBoundingClientRect();
  if (!width || !height) return;
  const scale = window.devicePixelRatio || 1;
  scoreChart.width = Math.round(width * scale);
  scoreChart.height = Math.round(height * scale);
  const ctx = scoreChart.getContext("2d");
  ctx.scale(scale, scale);
  const left = chartLeft;
  const right = width - chartRight;
  const bottom = height - 24;
  const lastPly = scores.length - 1;
  const markedPly = scorePly ?? lastPly;
  const horizontal = (ply) => left + (right - left) * (ply - 1) / Math.max(1, lastPly - 1);
  const vertical = (score) => 10 + (bottom - 10) * (1 - score) / 2;
  ctx.font = "11px system-ui";
  ctx.fillStyle = "#50615a";
  ctx.textBaseline = "middle";
  for (const score of [1, 0, -1]) {
    const y = vertical(score);
    ctx.strokeStyle = score === 0 ? "#a1b5a8" : "#d9e0d9";
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(right, y);
    ctx.stroke();
    ctx.fillText(percent.format((score + 1) / 2), 2, y);
  }
  ctx.fillText("1 手", left, height - 9);
  if (lastPly > 1) {
    ctx.textAlign = "right";
    ctx.fillText(`${lastPly} 手`, right, height - 9);
  }
  ctx.beginPath();
  ctx.moveTo(horizontal(1), vertical(scores[1]));
  for (let ply = 2; ply < scores.length; ply += 1) {
    ctx.lineTo(horizontal(ply), vertical(scores[ply]));
  }
  ctx.strokeStyle = "#226753";
  ctx.lineWidth = 2;
  ctx.lineJoin = "round";
  ctx.stroke();
  if (markedPly !== lastPly) {
    ctx.beginPath();
    ctx.moveTo(horizontal(markedPly), 10);
    ctx.lineTo(horizontal(markedPly), bottom);
    ctx.strokeStyle = "#a1b5a8";
    ctx.lineWidth = 1;
    ctx.stroke();
  }
  ctx.beginPath();
  ctx.arc(horizontal(markedPly), vertical(scores[markedPly]), 3.5, 0, 2 * Math.PI);
  ctx.fillStyle = "#226753";
  ctx.fill();
  const score = scores[markedPly];
  const rate = percent.format((1 + score) / 2);
  const label = `第 ${markedPly} 手 · ${signed.format(score)} 分`;
  get("score-rate").textContent = rate;
  get("score-value").textContent = label;
  scoreChart.setAttribute("aria-label", `黑方得分率 ${rate}，${label}`);
}

new ResizeObserver(drawScores).observe(scoreChart);
scoreChart.addEventListener("pointermove", (event) => {
  if ((game.scores?.length ?? 0) < 2) return;
  const bounds = scoreChart.getBoundingClientRect();
  const relative = (event.clientX - bounds.left - chartLeft) / (bounds.width - chartLeft - chartRight);
  const ply = 1 + Math.round(Math.max(0, Math.min(1, relative)) * (game.scores.length - 2));
  if (ply === scorePly) return;
  scorePly = ply;
  drawScores();
});
scoreChart.addEventListener("pointerleave", () => {
  scorePly = null;
  drawScores();
});

for (let i = 0; i < size; i += 1) {
  const column = document.createElement("span");
  column.textContent = files[i];
  get("columns").append(column);
  const row = document.createElement("span");
  row.textContent = i + 1;
  get("rows").append(row);
}
for (let cell = 0; cell < size * size; cell += 1) {
  const row = Math.floor(cell / size);
  const col = cell % size;
  const point = document.createElement("button");
  point.type = "button";
  point.className = "point";
  point.dataset.cell = cell;
  if (row === 0) point.classList.add("top");
  if (row === size - 1) point.classList.add("bottom");
  if (col === 0) point.classList.add("left");
  if (col === size - 1) point.classList.add("right");
  if (cell === center || (Math.abs(row - middle) === 3 && Math.abs(col - middle) === 3)) {
    point.classList.add("star");
  }
  const stone = document.createElement("span");
  stone.className = "stone";
  stone.setAttribute("aria-hidden", "true");
  point.append(stone);
  point.addEventListener("click", () => {
    if (point.getAttribute("aria-disabled") === "true") return;
    focusCell = cell;
    play({ moves: [...game.moves, cell], human });
  });
  point.addEventListener("focus", () => {
    if (focusCell === cell) return;
    points[focusCell].tabIndex = -1;
    focusCell = cell;
    point.tabIndex = 0;
  });
  points.push(point);
  board.append(point);
}

board.addEventListener("keydown", (event) => {
  const [row, col] = [Math.floor(focusCell / size), focusCell % size];
  const next = {
    ArrowUp: [row - 1, col], ArrowDown: [row + 1, col],
    ArrowLeft: [row, col - 1], ArrowRight: [row, col + 1],
  }[event.key];
  if (!next) return;
  event.preventDefault();
  if (next.every((n) => n >= 0 && n < size)) points[next[0] * size + next[1]].focus();
});

function lastHumanMove() {
  const parity = human === "black" ? 0 : 1;
  const last = game.moves.length - 1;
  return last % 2 === parity ? last : last - 1;
}

function render() {
  const moves = request?.moves ?? game.moves;
  const shownHuman = request?.human ?? human;
  const shownAnalysis = request?.analysis ?? analysis;
  const reply = request ? null : shownAnalysis ? analysisReply : game.reply;
  const pieces = Array(size * size).fill(null);
  moves.forEach((cell, ply) => { pieces[cell] = ply % 2 === 0 ? "black" : "white"; });
  const last = moves.at(-1);
  const ready = !loading && !request && game.status === "live" && (analysis || game.turn === human);
  board.dataset.human = shownAnalysis ? game.turn : shownHuman;
  board.setAttribute("aria-busy", String(Boolean(request)));

  points.forEach((point, cell) => {
    const color = pieces[cell];
    const playable = ready && !color;
    point.classList.toggle("playable", playable);
    point.classList.toggle("occupied", Boolean(color));
    point.classList.toggle("last", cell === last);
    point.classList.toggle("winning", !request && game.winning_cells.includes(cell));
    const suggested = shownAnalysis && reply?.cell === cell;
    point.classList.toggle("suggested", suggested);
    point.firstElementChild.className = color ? `stone ${color}` : "stone";
    point.tabIndex = cell === focusCell ? 0 : -1;
    point.setAttribute("aria-disabled", String(!playable));
    point.setAttribute("aria-label", `${coordinate(cell)} ${color ? colorText(color) + "子" : suggested ? "推荐落点" : "空位"}`);
  });

  let status;
  let statusLabel = shownAnalysis ? "分析模式" : "对局进行中";
  let marker = game.turn;
  if (loading) {
    status = "连接引擎中";
  } else if (request) {
    marker = moves.length % 2 === 0 ? "black" : "white";
    status = shownAnalysis ? "正在分析" : marker === shownHuman ? "同步棋盘中" : "电脑思考中";
  } else if (game.status === "draw") {
    status = "和棋";
    statusLabel = "棋局结束";
    marker = "draw";
  } else if (game.status !== "live") {
    status = shownAnalysis ? `${colorText(game.status)}方获胜` : game.status === human ? "你赢了" : "电脑赢了";
    statusLabel = `${colorText(game.status)}方连成五子`;
    marker = game.status;
  } else if (shownAnalysis) {
    status = `${colorText(game.turn)}方待走`;
    statusLabel = analysisController ? "正在分析" :
      analysisPaused ? "分析已暂停" : analysisReply ? "分析完成" : "局面分析";
  } else {
    status = game.turn === human ? "轮到你落子" : "电脑待落子";
  }
  get("status-text").textContent = status;
  get("status-label").textContent = statusLabel;
  get("turn-stone").className = `turn-stone ${marker}`;
  get("human-color").textContent = `执${colorText(shownHuman)}`;
  get("engine-color").textContent = `执${colorText(opposite(shownHuman))}`;
  get("human-swatch").className = `swatch ${shownHuman}`;
  get("engine-swatch").className = `swatch ${opposite(shownHuman)}`;
  get("ply-count").textContent = `${moves.length} 手`;
  get("last-move").textContent = last === undefined ? "—" : coordinate(last);
  get("active-engine").textContent = valueLabel ? `Value · ${valueLabel}` : "";
  get("reply-cell").textContent = reply ? coordinate(reply.cell) : "—";
  get("reply-depth").textContent = reply ? reply.depth : "—";
  get("reply-nodes").textContent = reply ? number.format(reply.nodes) : "—";
  const mate = reply?.mate;
  const mateText = mate ? `${colorText(mate.winner)}方必胜 · M${mate.plies}` : "—";
  const mateField = get("reply-mate");
  if (mateField.textContent !== mateText) mateField.textContent = mateText;
  mateField.dataset.found = String(Boolean(mate));
  get("reply-time").textContent = reply ? `${number.format(Math.round(reply.elapsed_ms))} ms` : "—";
  get("reply-budget").textContent = shownAnalysis ? "不限" :
    reply?.time_ms != null ? `${number.format(reply.time_ms)} ms` : "—";
  get("reply-nps").textContent = reply?.elapsed_ms > 0 ?
    number.format(Math.round(reply.nodes * 1000 / reply.elapsed_ms)) : "—";
  get("reply-threads").textContent = reply?.threads ?? "—";
  get("reply-score").textContent = reply?.score != null ? percent.format((1 + reply.score) / 2) : "—";
  drawScores();
  get("error").textContent = error;
  get("error").hidden = !error;
  restart.disabled = loading || Boolean(request);
  undo.disabled = loading || Boolean(request) || (analysis ? !game.moves.length : lastHumanMove() < 0);
  moveTime.disabled = loading || Boolean(request);
  searchThreads.disabled = loading || Boolean(request);
  analysisMode.disabled = loading || (analysis ? Boolean(request) : game.status !== "live");
  analysisMode.setAttribute("aria-pressed", String(shownAnalysis));
  analysisMode.textContent = shownAnalysis ? "结束分析" : "分析当前";
  analyze.disabled = !shownAnalysis || loading || Boolean(request) || game.status !== "live";
  analyze.textContent = !shownAnalysis || analysisController ? "暂停分析" : "继续分析";
}

function stopAnalysis() {
  const controller = analysisController;
  analysisController = null;
  controller?.abort();
}

async function startAnalysis() {
  if (!analysis || analysisPaused || request || game.status !== "live" || analysisController) return;
  if (!searchThreads.reportValidity()) return;
  const controller = new AbortController();
  analysisController = controller;
  error = "";
  render();
  try {
    const response = await fetch("/api/analysis", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ moves: game.moves, threads: searchThreads.valueAsNumber }),
      signal: controller.signal,
    });
    if (!response.ok || !response.body) {
      const result = await response.json().catch(() => null);
      throw new Error(result?.message ?? "无法开始分析。");
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let pending = "";
    while (analysisController === controller) {
      const { value, done } = await reader.read();
      if (done || analysisController !== controller) break;
      pending += decoder.decode(value, { stream: true });
      const lines = pending.split("\n");
      pending = lines.pop();
      for (const line of lines) {
        if (line.startsWith("data:")) analysisReply = JSON.parse(line.slice(5));
      }
      render();
    }
  } catch (cause) {
    if (analysisController === controller) {
      error = cause instanceof Error ? cause.message : "分析中断。";
    }
  } finally {
    if (analysisController === controller) {
      stopAnalysis();
      render();
    }
  }
}

async function play(next) {
  next.analysis ??= analysis;
  if (!searchThreads.reportValidity()) return false;
  if (!next.analysis) {
    // Validation must also work while the time input is hidden in analysis mode.
    let time = moveTime.valueAsNumber;
    if (!Number.isInteger(time) || time < Number(moveTime.min) || time > Number(moveTime.max)) {
      if (!analysis) {
        moveTime.reportValidity();
        return false;
      }
      time = defaultMoveTime;
      moveTime.value = time;
    }
    next.time_ms = time;
  }
  next.threads = searchThreads.valueAsNumber;
  stopAnalysis();
  playController?.abort();
  const controller = new AbortController();
  playController = controller;
  request = next;
  error = "";
  render();
  try {
    const response = await fetch("/api/play", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(next),
      signal: controller.signal,
    });
    const result = await response.json().catch(() => null);
    if (playController !== controller) return false;
    if (!response.ok || !result) throw new Error(result?.message ?? "引擎暂时未响应，请重试。");
    game = result;
    analysisReply = null;
    scorePly = null;
    human = next.human;
    if (analysis !== next.analysis) analysisPaused = false;
    analysis = next.analysis;
    return true;
  } catch (cause) {
    if (playController === controller) {
      error = cause instanceof Error ? cause.message : "落子失败，请重试。";
    }
    return false;
  } finally {
    if (playController === controller) {
      playController = null;
      request = null;
      render();
      if (!error) void startAnalysis();
    }
  }
}

function returnToBoard(cell) {
  points[cell].focus({ preventScroll: true });
  board.scrollIntoView({ block: "nearest" });
}

restart.addEventListener("click", async () => {
  const side = analysis ? human : document.querySelector('input[name="human"]:checked').value;
  if (await play({ moves: [], human: side })) returnToBoard(center);
});
undo.addEventListener("click", async () => {
  const previous = analysis ? game.moves.length - 1 : lastHumanMove();
  const cell = game.moves[previous];
  if (await play({ moves: game.moves.slice(0, previous), human })) returnToBoard(cell);
});
analysisMode.addEventListener("click", () => {
  if (analysis) {
    stopAnalysis();
    analysis = false;
    analysisPaused = false;
    // 电脑待走时，若分析流已给出结论，直接落这手经长期预算验证的棋，
    // 不再用每手限时的短预算重新搜索一遍。
    const engineTurn = game.status === "live" && game.turn !== human;
    const verified = engineTurn ? analysisReply : null;
    analysisReply = null;
    render();
    if (engineTurn) {
      void play(verified
        ? { moves: [...game.moves, verified.cell], human }
        : { moves: game.moves, human });
    }
  } else if (request) {
    void play({ moves: request.moves, human: request.human, analysis: true });
  } else {
    analysis = true;
    analysisPaused = false;
    render();
    void startAnalysis();
  }
});
analyze.addEventListener("click", () => {
  analysisPaused = Boolean(analysisController);
  if (analysisPaused) {
    stopAnalysis();
    render();
  } else {
    void startAnalysis();
  }
});
searchThreads.addEventListener("change", () => {
  if (analysisController && searchThreads.reportValidity()) {
    stopAnalysis();
    void startAnalysis();
  }
});
window.addEventListener("pagehide", stopAnalysis);
window.addEventListener("pageshow", (event) => {
  if (event.persisted) void startAnalysis();
});

async function initialize() {
  render();
  try {
    const response = await fetch("/api/settings");
    if (!response.ok) throw new Error("无法获取引擎设置。");
    const settings = await response.json();
    valueLabel = settings.model_label;
    moveTime.min = settings.min_time_ms;
    moveTime.max = settings.max_time_ms;
    defaultMoveTime = settings.time_ms;
    moveTime.value = defaultMoveTime;
    searchThreads.max = settings.max_threads;
    searchThreads.value = settings.threads;
    loading = false;
    moveTime.disabled = false;
    searchThreads.disabled = false;
    await play({ moves: [], human });
  } catch (cause) {
    loading = false;
    error = cause instanceof Error ? cause.message : "无法连接引擎。";
    render();
  }
}
initialize();
