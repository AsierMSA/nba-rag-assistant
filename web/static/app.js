const chatLog = document.querySelector("#chatLog");
const chatForm = document.querySelector("#chatForm");
const questionInput = document.querySelector("#questionInput");
const sendButton = document.querySelector("#sendButton");
const clearButton = document.querySelector("#clearButton");
const sourceRail = document.querySelector("#sourceRail");
const statusLine = document.querySelector("#statusLine");
const retrievalLine = document.querySelector("#retrievalLine");
const indexStats = document.querySelector("#indexStats");
const modeSelect = document.querySelector("#modeSelect");
const profileSelect = document.querySelector("#profileSelect");
const sourceSelect = document.querySelector("#sourceSelect");
const topKInput = document.querySelector("#topKInput");
const chunkInput = document.querySelector("#chunkInput");
const modelInput = document.querySelector("#modelInput");
const embeddingInput = document.querySelector("#embeddingInput");
const rerankInput = document.querySelector("#rerankInput");
const uploadForm = document.querySelector("#uploadForm");
const documentInput = document.querySelector("#documentInput");
const uploadButton = document.querySelector("#uploadButton");
const uploadStatus = document.querySelector("#uploadStatus");
const userDocsList = document.querySelector("#userDocsList");
const activeDocBar = document.querySelector("#activeDocBar");
const activeDocLabel = document.querySelector("#activeDocLabel");
const clearActiveDocBtn = document.querySelector("#clearActiveDocBtn");
const themeToggle = document.querySelector("#themeToggle");
const profileHint = document.querySelector("#profileHint");
const stopButton = document.querySelector("#stopButton");
const newChatButton = document.querySelector("#newChatButton");
const chatHistoryList = document.querySelector("#chatHistoryList");

// New layout selectors
const sidebarToggle = document.querySelector("#sidebarToggle");
const appShell = document.querySelector("#appShell");
const welcomeContainer = document.querySelector("#welcomeContainer");
const sourceContainer = document.querySelector("#sourceContainer");
const composerContainer = document.querySelector(".composer-container");

// Cumulative water savings for this session (in ml)
let totalWaterSavedMl = 0;
let isStreaming = false;
let conversationHistory = [];
let activeRequestController = null;
let chatSessions = [];
let activeChatId = null;
let selectedUserDoc = null;

const CHAT_HISTORY_STORAGE_KEY = "nba-rag-chat-history-v1";
const ACTIVE_CHAT_STORAGE_KEY = "nba-rag-active-chat-v1";
const MAX_STORED_CHATS = 20;
const MAX_STORED_MESSAGES = 24;
const MAX_STORED_MESSAGE_CHARS = 6000;

let PROFILE_PRESETS = {
  fast: {
    model: "gemma3:1b",
    topK: 2,
    maxChunkChars: 320,
    maxPredict: 120,
    numCtx: 1024,
    temperature: 0.0,
    rerank: false,
    hint: "Respuesta breve con menos contexto y menor coste local.",
  },
  normal: {
    model: "phi4-mini",
    topK: 5,
    maxChunkChars: 650,
    maxPredict: 380,
    numCtx: 2048,
    temperature: 0.0,
    rerank: false,
    hint: "Equilibrio óptimo entre precisión, fidelidad y latencia mínima.",
  },
  precise: {
    model: "phi4-mini",
    topK: 5,
    maxChunkChars: 600,
    maxPredict: 420,
    numCtx: 3072,
    temperature: 0.0,
    rerank: true,
    hint: "Más contexto para comparaciones o preguntas legales.",
  },
  expert: {
    model: "phi4-mini",
    topK: 6,
    maxChunkChars: 800,
    maxPredict: 600,
    numCtx: 4096,
    temperature: 0.0,
    rerank: true,
    hint: "Respuesta para usuarios que conocen salary cap, aprons, excepciones y reglas.",
  },
  gemma4: {
    model: "gemma4:e2b",
    topK: 4,
    maxChunkChars: 640,
    maxPredict: 420,
    numCtx: 4096,
    temperature: 0.0,
    rerank: true,
    hint: "Perfil experimental Gemma 4 E2B; más pesado en disco, pero razonable para probar en 16 GB de RAM.",
  },
  phi4: {
    model: "phi4-mini",
    topK: 5,
    maxChunkChars: 650,
    maxPredict: 380,
    numCtx: 2048,
    temperature: 0.0,
    rerank: false,
    hint: "Perfil SOTA SLM (3.8B): alta fidelidad de citas, rigor lógico y seguimiento estricto de contexto.",
  },
};

function activeProfile() {
  return PROFILE_PRESETS[profileSelect.value] ?? PROFILE_PRESETS.normal;
}

function syncProfiles(profiles = {}) {
  const labels = {
    fast: "Rápida",
    normal: "Normal",
    precise: "Precisa",
    expert: "Técnica",
    gemma4: "Gemma 4 E2B",
    phi4: "Phi-4 Mini (3.8B)",
  };
  for (const [key, value] of Object.entries(profiles)) {
    PROFILE_PRESETS[key] = {
      model: value.model ?? PROFILE_PRESETS[key]?.model ?? "qwen2.5:3b-instruct",
      topK: value.top_k ?? PROFILE_PRESETS[key]?.topK ?? 3,
      maxChunkChars: value.max_chunk_chars ?? PROFILE_PRESETS[key]?.maxChunkChars ?? 520,
      maxPredict: value.num_predict ?? PROFILE_PRESETS[key]?.maxPredict ?? 280,
      numCtx: value.num_ctx ?? PROFILE_PRESETS[key]?.numCtx ?? 2048,
      temperature: value.temperature ?? PROFILE_PRESETS[key]?.temperature ?? 0.1,
      rerank: value.enable_rerank ?? PROFILE_PRESETS[key]?.rerank ?? false,
      hint: value.hint ?? PROFILE_PRESETS[key]?.hint ?? "",
    };
    if (![...profileSelect.options].some((option) => option.value === key)) {
      const option = document.createElement("option");
      option.value = key;
      option.textContent = value.label ?? labels[key] ?? key;
      profileSelect.appendChild(option);
    }
  }
}

function selectModelIfAvailable(modelName) {
  if ([...modelInput.options].some((option) => option.value === modelName)) {
    modelInput.value = modelName;
  }
}

function applyProfile() {
  const profile = activeProfile();
  topKInput.value = profile.topK;
  chunkInput.value = profile.maxChunkChars;
  rerankInput.checked = profile.rerank;
  selectModelIfAvailable(profile.model);
  if (profileHint) profileHint.textContent = profile.hint;
}

function applyTheme(theme) {
  const isDark = theme === "dark";
  document.documentElement.dataset.theme = theme;
  themeToggle.setAttribute("aria-pressed", String(isDark));
  themeToggle.setAttribute(
    "aria-label",
    isDark ? "Activar modo claro" : "Activar modo noche",
  );
  const label = themeToggle.querySelector(".theme-toggle-label");
  if (label) label.textContent = isDark ? "Día" : "Noche";
}

function initialTheme() {
  const saved = localStorage.getItem("rag-theme");
  if (saved === "dark" || saved === "light") {
    return saved;
  }
  return "light";
}

/* ── Sidebar Layout Control ────────────────────────────── */
function applySidebarState(isCollapsed) {
  if (isCollapsed) {
    appShell.classList.add("sidebar-collapsed");
    appShell.classList.remove("sidebar-active");
  } else {
    appShell.classList.remove("sidebar-collapsed");
    if (window.innerWidth <= 768) {
      appShell.classList.add("sidebar-active");
    }
  }
}

function toggleSidebar() {
  const isCollapsed = !appShell.classList.contains("sidebar-collapsed");
  localStorage.setItem("rag-sidebar-collapsed", String(isCollapsed));
  applySidebarState(isCollapsed);
}

function initialSidebarState() {
  if (window.innerWidth <= 768) return true; // always collapsed initially on mobile
  const saved = localStorage.getItem("rag-sidebar-collapsed");
  return saved === "true";
}

/* ── Persistent Chat History ───────────────────────────── */
function newChatId() {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `chat-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function cleanStoredMessage(message) {
  const role = message?.role === "assistant" ? "assistant" : "user";
  const content = String(message?.content || "").slice(0, MAX_STORED_MESSAGE_CHARS);
  if (!content.trim()) return null;
  return {
    role,
    content,
    contextual: message?.contextual === true,
  };
}

function loadChatSessions() {
  try {
    const parsed = JSON.parse(localStorage.getItem(CHAT_HISTORY_STORAGE_KEY) || "[]");
    if (!Array.isArray(parsed)) return [];
    return parsed.slice(0, MAX_STORED_CHATS).map((session) => ({
      id: String(session?.id || newChatId()),
      title: String(session?.title || "Nueva conversación").slice(0, 72),
      createdAt: Number(session?.createdAt) || Date.now(),
      updatedAt: Number(session?.updatedAt) || Date.now(),
      messages: Array.isArray(session?.messages)
        ? session.messages.map(cleanStoredMessage).filter(Boolean).slice(-MAX_STORED_MESSAGES)
        : [],
    })).filter((session) => session.messages.length);
  } catch (_) {
    return [];
  }
}

function persistChatSessions() {
  chatSessions.sort((first, second) => second.updatedAt - first.updatedAt);
  chatSessions = chatSessions.slice(0, MAX_STORED_CHATS);
  try {
    localStorage.setItem(CHAT_HISTORY_STORAGE_KEY, JSON.stringify(chatSessions));
    if (activeChatId) {
      localStorage.setItem(ACTIVE_CHAT_STORAGE_KEY, activeChatId);
    } else {
      localStorage.removeItem(ACTIVE_CHAT_STORAGE_KEY);
    }
  } catch (_) {
    // The chat remains usable even when private mode or a full quota blocks storage.
  }
}

function chatTitle(question) {
  const clean = String(question || "").replace(/\s+/g, " ").trim();
  if (clean.length <= 46) return clean || "Nueva conversación";
  return `${clean.slice(0, 45).trimEnd()}…`;
}

function historyDate(timestamp) {
  const date = new Date(timestamp);
  const today = new Date();
  if (date.toDateString() === today.toDateString()) {
    return date.toLocaleTimeString("es-ES", { hour: "2-digit", minute: "2-digit" });
  }
  return date.toLocaleDateString("es-ES", { day: "2-digit", month: "short" });
}

function renderChatHistory() {
  if (!chatHistoryList) return;
  chatHistoryList.replaceChildren();
  if (!chatSessions.length) {
    const empty = document.createElement("p");
    empty.className = "history-empty";
    empty.textContent = "Tus conversaciones aparecerán aquí y seguirán disponibles al volver.";
    chatHistoryList.appendChild(empty);
    return;
  }

  for (const session of chatSessions) {
    const item = document.createElement("div");
    item.className = `history-item${session.id === activeChatId ? " active" : ""}`;

    const open = document.createElement("button");
    open.type = "button";
    open.className = "history-open";
    open.title = session.title;
    open.addEventListener("click", () => openChatSession(session.id));

    const title = document.createElement("span");
    title.className = "history-title";
    title.textContent = session.title;
    const date = document.createElement("span");
    date.className = "history-date";
    date.textContent = historyDate(session.updatedAt);
    open.append(title, date);

    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "history-delete";
    remove.title = "Eliminar conversación";
    remove.setAttribute("aria-label", `Eliminar ${session.title}`);
    remove.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 6h10l-.7 14H7.7L7 6Zm2.3 2 .45 10h4.5l.45-10H9.3ZM9 3h6l1 1h4v2H4V4h4l1-1Z"/></svg>';
    remove.addEventListener("click", () => deleteChatSession(session.id));

    item.append(open, remove);
    chatHistoryList.appendChild(item);
  }
}

function resetChatSurface() {
  chatLog.replaceChildren();
  conversationHistory = [];
  sourceRail.replaceChildren();
  if (sourceContainer) sourceContainer.style.display = "none";
  const waterCounter = document.getElementById("waterCounter");
  if (waterCounter) waterCounter.style.display = "none";
  const waterCounterValue = document.getElementById("waterCounterValue");
  if (waterCounterValue) waterCounterValue.textContent = "0 ml";
  totalWaterSavedMl = 0;
  retrievalLine.textContent = "Listo para consultar";
  updateFloatingLayout();
  checkChatState();
}

function contextualMessagesFor(session) {
  const messages = session.messages
    .filter((message) => message.contextual)
    .map((message) => ({ role: message.role, content: message.content }));
  while (messages.length && messages.at(-1).role !== "assistant") messages.pop();
  return messages.slice(-12);
}

function openChatSession(sessionId) {
  const session = chatSessions.find((item) => item.id === sessionId);
  if (!session) return;
  activeChatId = session.id;
  resetChatSurface();
  for (const message of session.messages) {
    addMessage(message.role, message.content);
  }
  conversationHistory = contextualMessagesFor(session);
  renderChatHistory();
  persistChatSessions();
  checkChatState();
  scrollChatToBottom({ force: true });
}

function startNewChat() {
  activeRequestController?.abort();
  activeChatId = null;
  resetChatSurface();
  renderChatHistory();
  persistChatSessions();
  questionInput.focus();
}

function deleteChatSession(sessionId) {
  chatSessions = chatSessions.filter((session) => session.id !== sessionId);
  if (activeChatId === sessionId) {
    activeChatId = null;
    resetChatSurface();
  }
  renderChatHistory();
  persistChatSessions();
}

function ensureChatSession(question) {
  let session = chatSessions.find((item) => item.id === activeChatId);
  if (!session) {
    const now = Date.now();
    session = {
      id: newChatId(),
      title: chatTitle(question),
      createdAt: now,
      updatedAt: now,
      messages: [],
    };
    chatSessions.unshift(session);
    activeChatId = session.id;
  }
  return session;
}

function appendChatMessage(sessionId, role, content, { contextual = false } = {}) {
  const session = chatSessions.find((item) => item.id === sessionId);
  const clean = cleanStoredMessage({ role, content, contextual });
  if (!session || !clean) return;
  session.messages.push(clean);
  session.messages = session.messages.slice(-MAX_STORED_MESSAGES);
  session.updatedAt = Date.now();
  persistChatSessions();
  renderChatHistory();
}

function completeChatTurn(sessionId, answer, { contextual = true } = {}) {
  const session = chatSessions.find((item) => item.id === sessionId);
  if (!session) return;
  const pendingUser = [...session.messages].reverse().find(
    (message) => message.role === "user" && !message.contextual,
  );
  if (pendingUser && contextual) pendingUser.contextual = true;
  appendChatMessage(sessionId, "assistant", answer, { contextual });
}

/* ── Welcome Screen State ───────────────────────────────── */
function checkChatState() {
  const hasMessages = chatLog.children.length > 0;
  if (hasMessages) {
    if (welcomeContainer) welcomeContainer.style.display = "none";
  } else {
    if (welcomeContainer) welcomeContainer.style.display = "flex";
  }
}

function setLayoutHeightVar(name, value) {
  document.documentElement.style.setProperty(name, `${Math.ceil(value)}px`);
}

function updateFloatingLayout() {
  const composerHeight = composerContainer?.getBoundingClientRect().height ?? 104;
  const sourcesVisible = sourceContainer && sourceContainer.style.display !== "none";
  const sourceHeight = sourcesVisible ? sourceContainer.getBoundingClientRect().height : 0;
  setLayoutHeightVar("--composer-height", composerHeight);
  setLayoutHeightVar("--source-height", sourceHeight);
}

function isNearChatBottom(threshold = 160) {
  const remaining = chatLog.scrollHeight - chatLog.scrollTop - chatLog.clientHeight;
  return remaining <= threshold;
}

function scrollChatToBottom({ force = false } = {}) {
  updateFloatingLayout();
  if (force || isStreaming || isNearChatBottom()) {
    chatLog.scrollTop = chatLog.scrollHeight;
  }
}

/* ── Composer Auto Grow ─────────────────────────────────── */
function resizeTextarea() {
  questionInput.style.height = "auto";
  const scrollHeight = questionInput.scrollHeight;
  const nextHeight = Math.min(scrollHeight, 180);
  questionInput.style.height = `${nextHeight}px`;
  updateFloatingLayout();
  scrollChatToBottom();
}

function resetTextarea() {
  questionInput.value = "";
  questionInput.style.height = "";
}

/* ── Chat Messages Rendering ────────────────────────────── */
function addMessage(role, text = "") {
  // Hide welcome screen immediately when adding a message
  if (welcomeContainer) {
    welcomeContainer.style.display = "none";
  }

  const article = document.createElement("article");
  article.className = `message ${role}`;

  // Assistant Avatar
  if (role === "assistant") {
    const avatar = document.createElement("div");
    avatar.className = "message-avatar";
    const img = document.createElement("img");
    img.src = "/static/nba-logo-on-transparent-background-free-vector.jpg";
    img.alt = "NBA";
    avatar.appendChild(img);
    article.appendChild(avatar);
  }

  const contentWrap = document.createElement("div");
  contentWrap.className = "message-content";

  const body = document.createElement("div");
  body.className = "message-body markdown-body";
  if (role === "assistant" && typeof marked !== "undefined" && text) {
    renderMarkdown(body, text);
  } else {
    body.textContent = text;
  }

  contentWrap.appendChild(body);
  article.appendChild(contentWrap);
  
  chatLog.appendChild(article);
  scrollChatToBottom({ force: true });
  body.messageArticle = article;
  return body;
}

function renderMarkdown(target, markdown) {
  if (typeof marked === "undefined") {
    target.textContent = markdown;
    return;
  }
  const template = document.createElement("template");
  template.innerHTML = marked.parse(markdown);
  template.content.querySelectorAll("script, iframe, object, embed, style").forEach((node) => node.remove());
  template.content.querySelectorAll("*").forEach((node) => {
    for (const attribute of [...node.attributes]) {
      const name = attribute.name.toLowerCase();
      const value = attribute.value.trim().toLowerCase();
      if (name.startsWith("on") || ((name === "href" || name === "src") && value.startsWith("javascript:"))) {
        node.removeAttribute(attribute.name);
      }
    }
  });
  target.replaceChildren(template.content.cloneNode(true));
}

function setThinking(body, text = "Pensando") {
  body.classList.add("thinking");
  body.replaceChildren();

  const contentWrap = body.closest(".message-content") || body.parentElement;
  if (contentWrap) {
    contentWrap.querySelectorAll(".shimmer-loader").forEach((loader) => loader.remove());
  }

  // Shimmer effect container
  const loader = document.createElement("div");
  loader.className = "shimmer-loader";
  const label = document.createElement("div");
  label.className = "thinking-label";
  label.textContent = text;
  loader.appendChild(label);
  for (let i = 0; i < 3; i++) {
    const line = document.createElement("div");
    line.className = "shimmer-line";
    loader.appendChild(line);
  }
  
  if (contentWrap) {
    contentWrap.appendChild(loader);
  }
  scrollChatToBottom({ force: true });
}

function clearThinking(body) {
  body.classList.remove("thinking");
  const contentWrap = body.closest(".message-content") || body.parentElement;
  if (contentWrap) {
    contentWrap.querySelectorAll(".shimmer-loader").forEach((loader) => loader.remove());
  }
}

function compactConversationText(text, maxChars = 900) {
  return String(text || "").replace(/\s+/g, " ").trim().slice(0, maxChars);
}

function recentConversationForPayload() {
  return conversationHistory.slice(-6).map((message) => ({
    role: message.role,
    content: compactConversationText(message.content),
  })).filter((message) => message.content);
}

function rememberConversation(question, answer) {
  const cleanQuestion = compactConversationText(question);
  const cleanAnswer = compactConversationText(answer);
  if (!cleanQuestion || !cleanAnswer) return;
  conversationHistory.push({ role: "user", content: cleanQuestion });
  conversationHistory.push({ role: "assistant", content: cleanAnswer });
  conversationHistory = conversationHistory.slice(-12);
}

function setBusy(isBusy) {
  sendButton.disabled = isBusy;
  questionInput.disabled = isBusy;
  if (stopButton) stopButton.hidden = !isBusy;
}

function renderAnswerActions(body, answer) {
  const contentWrap = body.closest(".message-content") || body.parentElement;
  if (!contentWrap || contentWrap.querySelector(".answer-actions") || !answer.trim()) return;
  const actions = document.createElement("div");
  actions.className = "answer-actions";

  const copy = document.createElement("button");
  copy.type = "button";
  copy.textContent = "Copiar";
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(answer);
      copy.textContent = "Copiado";
      window.setTimeout(() => { copy.textContent = "Copiar"; }, 1400);
    } catch (_) {
      copy.textContent = "No se pudo copiar";
    }
  });

  const sources = document.createElement("button");
  sources.type = "button";
  sources.textContent = "Ver evidencia";
  sources.addEventListener("click", () => {
    if (!sourceContainer) return;
    sourceContainer.open = true;
    sourceContainer.scrollIntoView({ behavior: "smooth", block: "nearest" });
  });
  actions.append(copy, sources);
  contentWrap.appendChild(actions);
}

function setUploadBusy(isBusy) {
  if (uploadButton) uploadButton.disabled = isBusy;
  if (documentInput) documentInput.disabled = isBusy;
}

function friendlyError(message) {
  const text = String(message || "No se pudo completar la consulta.");
  if (text.includes("Ollama no esta instalado") || text.includes("Ollama no está instalado")) {
    return "El modelo local no está disponible. Inicia Ollama o revisa su configuración y vuelve a intentarlo.";
  }
  if (text.includes("No hay chunks indexados")) {
    return "Todavía no hay documentos indexados. Carga el corpus antes de hacer una consulta normativa.";
  }
  if (text.includes("Qdrant no")) {
    return "La base documental no está disponible ahora mismo. Inicia Qdrant o usa el índice SQLite.";
  }
  return text;
}

function renderApiResults(apiResults = []) {
  for (const result of apiResults) {
    const card = document.createElement("article");
    card.className = "source-card api-card";
    const header = document.createElement("header");
    const title = document.createElement("strong");
    title.textContent = result.title || "NBA API";
    const badge = document.createElement("span");
    badge.textContent = result.cache_hit ? "Cache" : "NBA API";
    header.append(title, badge);
    card.appendChild(header);

    const summary = document.createElement("p");
    summary.textContent = result.error
      ? `Error: ${result.error}`
      : `${result.summary || result.source || "Datos de NBA Stats"}${result.cache_hit ? " · cache local" : ""}`;
    card.appendChild(summary);

    if (Array.isArray(result.rows) && result.rows.length && Array.isArray(result.fields)) {
      const table = document.createElement("table");
      table.className = "api-table";
      const thead = document.createElement("thead");
      const headerRow = document.createElement("tr");
      for (const field of result.fields.slice(0, 7)) {
        const th = document.createElement("th");
        th.textContent = field;
        headerRow.appendChild(th);
      }
      thead.appendChild(headerRow);
      table.appendChild(thead);

      const tbody = document.createElement("tbody");
      for (const row of result.rows.slice(0, 6)) {
        const tr = document.createElement("tr");
        for (const field of result.fields.slice(0, 7)) {
          const td = document.createElement("td");
          td.textContent = row[field] ?? "";
          tr.appendChild(td);
        }
        tbody.appendChild(tr);
      }
      table.appendChild(tbody);
      card.appendChild(table);
    }

    sourceRail.appendChild(card);
  }
}

function displayApiFields(result) {
  const fields = Array.isArray(result.fields) ? result.fields : [];
  if (!fields.length) return [];

  const preferredByKind = {
    standings: [
      "Division",
      "DivisionRank",
      "Conference",
      "PlayoffRank",
      "TeamCity",
      "TeamName",
      "WINS",
      "LOSSES",
      "WinPCT",
    ],
    player_stats: [
      "SEASON_ID",
      "TEAM_ABBREVIATION",
      "PLAYER_AGE",
      "GP",
      "PTS",
      "REB",
      "AST",
    ],
    roster: [
      "PLAYER",
      "NUM",
      "POSITION",
      "HEIGHT",
      "WEIGHT",
      "AGE",
      "SCHOOL",
    ],
    team_stats: [
      "TEAM_NAME",
      "GP",
      "W",
      "L",
      "W_PCT",
      "PTS",
      "REB",
      "AST",
    ],
    team_games: [
      "GAME_DATE",
      "MATCHUP",
      "WL",
      "PTS",
      "REB",
      "AST",
      "PLUS_MINUS",
    ],
  };
  const preferred = preferredByKind[result.kind] ?? [];
  const ordered = [
    ...preferred.filter((field) => fields.includes(field)),
    ...fields.filter((field) => !preferred.includes(field)),
  ];
  return ordered.slice(0, 8);
}

function appendApiTable(container, result, { maxRows = 8 } = {}) {
  if (!Array.isArray(result.rows) || !result.rows.length) return false;
  const fields = displayApiFields(result);
  if (!fields.length) return false;

  const tableWrap = document.createElement("div");
  tableWrap.className = "answer-api-table-wrap";
  const table = document.createElement("table");
  table.className = "answer-api-table";

  const thead = document.createElement("thead");
  const headerRow = document.createElement("tr");
  for (const field of fields) {
    const th = document.createElement("th");
    th.textContent = field;
    headerRow.appendChild(th);
  }
  thead.appendChild(headerRow);
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  for (const row of result.rows.slice(0, maxRows)) {
    const tr = document.createElement("tr");
    for (const field of fields) {
      const td = document.createElement("td");
      td.textContent = row[field] ?? "";
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  tableWrap.appendChild(table);
  container.appendChild(tableWrap);
  return true;
}

function renderSources(contexts = [], apiResults = []) {
  sourceRail.replaceChildren();
  const sourceCount = document.getElementById("sourceCount");
  const totalItems = contexts.length + apiResults.length;
  if (!totalItems) {
    if (sourceContainer) sourceContainer.style.display = "none";
    updateFloatingLayout();
    return;
  }
  if (sourceContainer) {
    sourceContainer.style.display = "block";
    if (sourceCount) sourceCount.textContent = totalItems;
  }
  renderApiResults(apiResults);
  for (const context of contexts) {
    const card = document.createElement("article");
    card.className = "source-card";
    const header = document.createElement("header");
    const title = document.createElement("strong");
    title.textContent = `[Fuente ${context.index}] ${context.source_file}`;
    const pages = document.createElement("span");
    pages.textContent = `p. ${context.page_start}-${context.page_end}`;
    const preview = document.createElement("p");
    preview.textContent = context.preview;
    header.append(title, pages);
    card.append(header, preview);
    sourceRail.appendChild(card);
  }
  requestAnimationFrame(() => {
    updateFloatingLayout();
    scrollChatToBottom();
  });
}

function formatDuration(seconds) {
  const safeSeconds = Number.isFinite(seconds) ? Math.max(0, seconds) : 0;
  if (safeSeconds < 1) {
    return "menos de 1 segundo";
  }
  const rounded = Math.round(safeSeconds);
  return `${rounded} ${rounded === 1 ? "segundo" : "segundos"}`;
}

function formatWh(value) {
  const safeValue = Number.isFinite(value) ? Math.max(0, value) : 0;
  if (safeValue < 1) return `${(safeValue * 1000).toFixed(0)} mWh`;
  return `${safeValue.toFixed(2)} Wh`;
}

function formatGrams(value) {
  const safeValue = Number.isFinite(value) ? Math.max(0, value) : 0;
  if (safeValue < 1) return `${(safeValue * 1000).toFixed(0)} mg CO2e`;
  return `${safeValue.toFixed(2)} g CO2e`;
}

function formatWater(valueLiters) {
  const safeValue = Number.isFinite(valueLiters) ? Math.max(0, valueLiters) : 0;
  if (safeValue < 1) return `${(safeValue * 1000).toFixed(1)} ml`;
  return `${safeValue.toFixed(2)} L`;
}

function formatRange(values, formatter) {
  if (!Array.isArray(values) || values.length < 2) return "";
  return `${formatter(values[0])}-${formatter(values[1])}`;
}

function getEcoSavingsText(impact) {
  if (!impact) return "";
  const waterSaved = impact.saved_water_l_range ? impact.saved_water_l_range[1] : 0;
  const co2Saved = impact.saved_co2e_g_range ? impact.saved_co2e_g_range[1] : 0;

  if (waterSaved > 0) {
    const ml = (waterSaved * 1000).toFixed(0);
    return `🌿 Esta consulta: +${ml} ml de agua ahorrados vs. la nube.`;
  } else if (co2Saved > 0) {
    const mg = (co2Saved * 1000).toFixed(0);
    return `🌿 Esta consulta: ${mg} mg de CO2e ahorrados.`;
  }
  return "🌿 Consulta local de bajo impacto.";
}

function addWaterSaving(impact) {
  if (!impact) return;
  const waterSavedL = impact.saved_water_l_range ? impact.saved_water_l_range[1] : 0;
  if (waterSavedL <= 0) return;

  const addedMl = Math.round(waterSavedL * 1000);
  totalWaterSavedMl += addedMl;

  const counterEl = document.getElementById("waterCounter");
  const valueEl = document.getElementById("waterCounterValue");
  if (!counterEl || !valueEl) return;

  const display = totalWaterSavedMl >= 1000
    ? `${(totalWaterSavedMl / 1000).toFixed(2)} L`
    : `${totalWaterSavedMl} ml`;

  valueEl.textContent = display;
  counterEl.style.display = "flex";

  // Bump animation
  counterEl.classList.remove("water-counter-bump");
  void counterEl.offsetWidth;
  counterEl.classList.add("water-counter-bump");
}

function renderAnswerFooter(body, contexts = [], timings = {}, apiResults = []) {
  clearThinking(body);
  const article = body.messageArticle || body.closest(".message");
  if (!article || article.querySelector(".answer-footer")) {
    return;
  }

  // Accumulate water savings in the bottom counter (no badge in chat)
  if (timings.impact) {
    addWaterSaving(timings.impact);
  }

  const elapsedSeconds = timings.elapsed_seconds ?? 0;
  const retrievalSeconds = timings.retrieval_seconds ?? null;
  const generationSeconds = timings.generation_seconds ?? null;
  const apiSeconds = timings.api_seconds ?? null;
  
  const contentWrap = body.closest(".message-content") || body.parentElement;
  if (!contentWrap) return;

  const footer = document.createElement("footer");
  footer.className = "answer-footer";

  const timing = document.createElement("div");
  timing.className = "answer-timing";
  const timingParts = [`Total ${formatDuration(elapsedSeconds)}`];
  if (apiSeconds !== null && apiSeconds > 0) timingParts.push(`NBA API ${formatDuration(apiSeconds)}`);
  if (retrievalSeconds !== null) timingParts.push(`búsqueda ${formatDuration(retrievalSeconds)}`);
  if (generationSeconds !== null) timingParts.push(`respuesta ${formatDuration(generationSeconds)}`);
  timing.textContent = timingParts.join(" · ");
  footer.appendChild(timing);

  const sourceList = document.createElement("details");
  sourceList.className = "answer-sources";
  const sourceTitle = document.createElement("summary");
  sourceTitle.textContent = `Fuentes utilizadas (${contexts.length + apiResults.length})`;
  sourceList.appendChild(sourceTitle);

  if (!contexts.length && !apiResults.length) {
    const empty = document.createElement("span");
    empty.textContent = "Sin fuentes recuperadas";
    sourceList.appendChild(empty);
  } else {
    const list = document.createElement("ol");
    for (const result of apiResults) {
      const item = document.createElement("li");
      item.textContent = `[NBA API] ${result.title || result.source || "NBA Stats"}`;
      list.appendChild(item);
    }
    for (const context of contexts) {
      const item = document.createElement("li");
      const displayFile = formatSourceName(context.source_file);
      item.textContent = `[Fuente ${context.index}] ${displayFile}, p. ${context.page_start}-${context.page_end}`;
      list.appendChild(item);
    }
    sourceList.appendChild(list);
  }

  const tableResults = apiResults.filter(
    (result) => !result.error && Array.isArray(result.rows) && result.rows.length,
  );
  if (tableResults.length) {
    const apiData = document.createElement("div");
    apiData.className = "answer-api-data";
    const apiTitle = document.createElement("strong");
    apiTitle.textContent = "Datos NBA API";
    apiData.appendChild(apiTitle);

    for (const result of tableResults) {
      const block = document.createElement("section");
      block.className = "answer-api-block";
      const title = document.createElement("div");
      title.className = "answer-api-title";
      title.textContent = result.title || result.source || "NBA Stats";
      block.appendChild(title);
      appendApiTable(block, result, { maxRows: 8 });
      apiData.appendChild(block);
    }

    footer.appendChild(apiData);
  }

  footer.appendChild(sourceList);
  contentWrap.appendChild(footer);
  scrollChatToBottom({ force: true });
}

function formatSourceName(sourceFile) {
  return String(sourceFile || "").replace(/^user\//i, "");
}

function updateSourceUi() {
  if (selectedUserDoc) {
    sourceSelect.value = "user";
    if (activeDocBar) activeDocBar.hidden = false;
    if (activeDocLabel) {
      activeDocLabel.textContent = `Filtrando por: ${formatSourceName(selectedUserDoc)}`;
    }
    if (questionInput) {
      questionInput.placeholder = `Pregunta sobre ${formatSourceName(selectedUserDoc)}…`;
    }
  } else {
    if (activeDocBar) activeDocBar.hidden = true;
    if (questionInput) {
      questionInput.placeholder = sourceSelect.value === "user"
        ? "Pregunta sobre tus documentos subidos…"
        : "Pregunta sobre reglas, CBA o datos NBA…";
    }
  }
}

function setSelectedUserDoc(sourceFile) {
  selectedUserDoc = sourceFile || null;
  updateSourceUi();
  renderUserDocs(lastStatusUserDocs);
  updateFloatingLayout();
}

let lastStatusUserDocs = [];

function renderUserDocs(userDocs = []) {
  lastStatusUserDocs = userDocs;
  if (!userDocsList) return;
  userDocsList.replaceChildren();
  if (!userDocs.length) {
    return;
  }
  if (selectedUserDoc && !userDocs.some((doc) => doc.source_file === selectedUserDoc)) {
    selectedUserDoc = null;
    updateSourceUi();
  }
  for (const doc of userDocs) {
    const item = document.createElement("div");
    item.className = "user-doc-item";
    if (selectedUserDoc === doc.source_file) {
      item.classList.add("is-active");
    }

    const selectBtn = document.createElement("button");
    selectBtn.type = "button";
    selectBtn.className = "user-doc-select";
    selectBtn.title = selectedUserDoc === doc.source_file
      ? "Quitar filtro y consultar todos los documentos"
      : `Consultar solo ${formatSourceName(doc.source_file)}`;
    const nameEl = document.createElement("strong");
    nameEl.textContent = formatSourceName(doc.source_file);
    const metaEl = document.createElement("span");
    metaEl.textContent = `${doc.chunks ?? 0} chunks`;
    selectBtn.append(nameEl, metaEl);
    selectBtn.addEventListener("click", () => {
      const nextDoc = selectedUserDoc === doc.source_file ? null : doc.source_file;
      if (nextDoc) {
        sourceSelect.value = "user";
      }
      setSelectedUserDoc(nextDoc);
    });

    const deleteBtn = document.createElement("button");
    deleteBtn.type = "button";
    deleteBtn.className = "user-doc-delete";
    deleteBtn.title = `Eliminar ${formatSourceName(doc.source_file)}`;
    deleteBtn.setAttribute("aria-label", `Eliminar ${formatSourceName(doc.source_file)}`);
    deleteBtn.textContent = "×";
    deleteBtn.addEventListener("click", () => deleteUserDocument(doc.source_file));

    item.append(selectBtn, deleteBtn);
    userDocsList.appendChild(item);
  }
}

async function deleteUserDocument(sourceFile) {
  const displayName = formatSourceName(sourceFile);
  if (uploadStatus) uploadStatus.textContent = `Eliminando ${displayName}...`;
  try {
    const response = await fetch(`/api/documents?source_file=${encodeURIComponent(sourceFile)}`, {
      method: "DELETE",
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || `No se pudo eliminar ${displayName}.`);
    }
    if (selectedUserDoc === sourceFile) {
      selectedUserDoc = null;
      updateSourceUi();
    }
    if (uploadStatus) uploadStatus.textContent = `${displayName} eliminado del índice.`;
    await loadStatus();
  } catch (error) {
    if (uploadStatus) uploadStatus.textContent = error.message;
  }
}

function renderStatus(data) {
  const chunkCount = data.chunk_count ?? 0;
  const qdrantCount = data.qdrant_count ?? 0;
  const backend = data.vector_backend === "qdrant" ? "Qdrant" : "SQLite";
  const usingQdrant = data.vector_backend === "qdrant" && data.qdrant_count != null;
  const visibleChunks = usingQdrant ? qdrantCount : chunkCount;
  
  statusLine.textContent = `Índice: ${backend} (${visibleChunks} chunks)`;
  indexStats.replaceChildren();

  // Impact summary in sidebar (simplified)
  const assumptions = data.impact_assumptions ?? {};
  const impactCard = document.createElement("div");
  impactCard.className = "impact-summary-card";
  impactCard.innerHTML = `
    <div class="eco-leaf">🍃</div>
    <div class="impact-info">
      <strong>Impacto Local</strong>
      <span>${assumptions.local_active_watts ?? 75}W activos</span>
      <small>Ahorro vs Cloud: ${formatWater(assumptions.frontier_water_l_low ?? 0.01)} - ${formatWater(assumptions.frontier_water_l_high ?? 0.05)} agua/query</small>
    </div>
  `;
  indexStats.appendChild(impactCard);

  // Documents list
  const sourceRows = usingQdrant && data.qdrant_sources?.length
    ? data.qdrant_sources
    : data.sources ?? [];

  renderUserDocs(sourceRows.filter((source) => source.source_kind === "user"));
  
  if (sourceRows.length > 0) {
    const docsHeader = document.createElement("h3");
    docsHeader.textContent = "Documentos";
    docsHeader.className = "sidebar-subtitle";
    indexStats.appendChild(docsHeader);
    
    for (const source of sourceRows) {
      const row = document.createElement("div");
      row.className = "source-chip-compact";
      const strong = document.createElement("strong");
      strong.textContent = formatSourceName(source.source_file);
      const span = document.createElement("span");
      span.textContent = source.source_kind === "user"
        ? `Propio · ${source.chunks ?? 0}`
        : `${source.chunks ?? 0} chunks`;
      row.append(strong, span);
      indexStats.appendChild(row);
    }
  }
}

async function loadStatus() {
  try {
    const response = await fetch("/api/status");
    renderStatus(await response.json());
  } catch (error) {
    statusLine.textContent = "Índice: no disponible";
  }
}

function replaceSelectOptions(select, values, fallbackValue, preservePrevious = true) {
  const previous = select.value || fallbackValue;
  const uniqueValues = [...new Set([fallbackValue, ...values].filter(Boolean))];
  select.replaceChildren();
  for (const value of uniqueValues) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    select.appendChild(option);
  }
  select.value = preservePrevious && uniqueValues.includes(previous) ? previous : fallbackValue;
}

async function loadModels() {
  try {
    const response = await fetch("/api/models");
    const data = await response.json();
    syncProfiles(data.response_profiles ?? {});
    replaceSelectOptions(modelInput, data.chat_models ?? [], "qwen2.5:3b-instruct", false);
    replaceSelectOptions(
      embeddingInput,
      data.embedding_models ?? [],
      data.active_embedding_model || "google:auto-free",
      false,
    );
    applyProfile();
  } catch (error) {
    // Static fallback options in the HTML are enough when Ollama is offline.
    applyProfile();
  }
}

function payloadFor(question) {
  const profile = activeProfile();
  return {
    question,
    conversationHistory: recentConversationForPayload(),
    mode: modeSelect.value,
    responseProfile: profileSelect.value,
    source: sourceSelect.value,
    sourceFile: selectedUserDoc,
    topK: Number(topKInput.value),
    maxChunkChars: Number(chunkInput.value),
    maxPredict: profile.maxPredict,
    numCtx: profile.numCtx,
    temperature: profile.temperature,
    model: modelInput.value.trim(),
    embeddingModel: embeddingInput.value.trim(),
    enableRerank: modeSelect.value !== "context" && rerankInput.checked,
  };
}

function updateMeta(meta) {
  const sourceLabels = {
    user: "documentos subidos",
    rules: "reglas",
    cba: "CBA",
    "rules+cba": "reglas+CBA",
  };
  const source = sourceLabels[meta.source_preference] || meta.source_preference || "auto";
  const focusedDoc = meta.source_file ? ` · ${formatSourceName(meta.source_file)}` : "";
  const model = meta.model ? ` · ${meta.model}` : "";
  const api = meta.api_results?.length ? ` · NBA API ${meta.api_results.length}` : "";
  const retrieval = meta.retrieval_seconds != null ? ` · búsqueda ${formatDuration(meta.retrieval_seconds)}` : "";
  retrievalLine.textContent = `${source}${focusedDoc} · ${meta.total_chunks} chunks${api}${model}${retrieval}`;
  renderSources(meta.contexts ?? [], meta.api_results ?? []);
}

async function uploadDocument() {
  const files = [...(documentInput?.files ?? [])];
  if (!files.length) {
    if (uploadStatus) uploadStatus.textContent = "Selecciona PDF, TXT, Markdown o DOCX.";
    return;
  }

  const formData = new FormData();
  const isBatch = files.length > 1;
  for (const file of files) {
    formData.append(isBatch ? "files" : "file", file);
  }
  formData.append("embedding_model", embeddingInput.value.trim() || "google:auto-free");
  setUploadBusy(true);
  if (uploadStatus) {
    uploadStatus.textContent = `Indexando ${files.length} archivo${files.length === 1 ? "" : "s"} en Qdrant...`;
  }

  try {
    const response = await fetch(
      isBatch ? "/api/documents/upload-batch" : "/api/documents/upload",
      {
        method: "POST",
        body: formData,
      },
    );
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "No se pudieron subir los documentos.");
    }
    if (uploadStatus) {
      if (isBatch) {
        const indexed = data.indexed ?? 0;
        const unchanged = data.unchanged ?? 0;
        const failed = data.failed ?? 0;
        const errorNames = (data.errors ?? []).map((item) => item.filename).join(", ");
        const unchangedText = unchanged ? `; ${unchanged} sin cambios` : "";
        const errorText = failed ? `; ${failed} con error (${errorNames})` : "";
        uploadStatus.textContent = `${indexed} archivo(s) listos${unchangedText}${errorText}. Fuente: Documentos subidos.`;
        if (indexed > 0) {
          sourceSelect.value = "user";
          selectedUserDoc = null;
        }
      } else {
        const doc = data.document || {};
        uploadStatus.textContent = doc.unchanged
          ? `${doc.filename || files[0].name}: ya estaba indexado. Fuente: Documentos subidos.`
          : `${doc.filename || files[0].name}: ${doc.chunks || 0} chunks indexados. Fuente activa.`;
        sourceSelect.value = "user";
        if (doc.source_file) {
          selectedUserDoc = doc.source_file;
        }
      }
    }
    if (documentInput) documentInput.value = "";
    updateSourceUi();
    await loadStatus();
  } catch (error) {
    if (uploadStatus) uploadStatus.textContent = error.message;
  } finally {
    setUploadBusy(false);
  }
}

async function ask(question) {
  isStreaming = true;
  const requestSession = ensureChatSession(question);
  const requestChatId = requestSession.id;
  appendChatMessage(requestChatId, "user", question);
  addMessage("user", question);
  const assistantBody = addMessage("assistant", "");
  setThinking(assistantBody);
  sourceRail.replaceChildren();
  if (sourceContainer) sourceContainer.style.display = "none";
  updateFloatingLayout();
  setBusy(true);
  activeRequestController = new AbortController();
  let responseStored = false;

  try {
    const response = await fetch("/api/ask-stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payloadFor(question)),
      signal: activeRequestController.signal,
    });
    if (!response.body) {
      throw new Error("Respuesta sin streaming.");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let answer = "";
    let currentMeta = { contexts: [], api_results: [] };
    let requestFailed = false;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop();

      for (const line of lines) {
        if (!line.trim()) continue;
        const event = JSON.parse(line);
        if (event.type === "progress") {
          setThinking(assistantBody, event.message || "Preparando la respuesta");
          retrievalLine.textContent = event.message || "Procesando consulta";
        } else if (event.type === "meta") {
          currentMeta = event;
          updateMeta(event);
          if (event.mode === "context") {
            clearThinking(assistantBody);
            assistantBody.textContent = "Fuentes y datos recuperados.";
          }
        } else if (event.type === "token") {
          answer += event.token;
          clearThinking(assistantBody);
          if (typeof marked !== "undefined") {
            renderMarkdown(assistantBody, answer);
          } else {
            assistantBody.textContent = answer;
          }
          scrollChatToBottom();
        } else if (event.type === "error") {
          requestFailed = true;
          clearThinking(assistantBody);
          retrievalLine.textContent = "Consulta no completada";
          assistantBody.messageArticle?.classList.add("error");
          assistantBody.textContent = friendlyError(event.message);
          completeChatTurn(requestChatId, assistantBody.textContent, { contextual: false });
          responseStored = true;
          renderAnswerFooter(
            assistantBody,
            currentMeta.contexts ?? [],
            event,
            currentMeta.api_results ?? [],
          );
        } else if (event.type === "done") {
          clearThinking(assistantBody);
          renderAnswerActions(assistantBody, answer);
          renderAnswerFooter(
            assistantBody,
            currentMeta.contexts ?? [],
            event,
            currentMeta.api_results ?? [],
          );
          const canUseAsContext = !requestFailed && event.generation_seconds !== 0 && modeSelect.value !== "context";
          if (!responseStored) {
            const storedAnswer = answer.trim() || assistantBody.textContent.trim() || "Sin respuesta.";
            completeChatTurn(requestChatId, storedAnswer, { contextual: canUseAsContext });
            responseStored = true;
          }
          if (canUseAsContext && activeChatId === requestChatId) {
            rememberConversation(question, answer);
          }
        }
      }
    }

    if (!assistantBody.textContent.trim()) {
      assistantBody.textContent = "Sin respuesta.";
    }
    if (!responseStored) {
      completeChatTurn(requestChatId, assistantBody.textContent, { contextual: false });
      responseStored = true;
    }
  } catch (error) {
    clearThinking(assistantBody);
    if (error.name === "AbortError") {
      assistantBody.textContent = "He detenido la consulta.";
      retrievalLine.textContent = "Consulta detenida";
    } else {
      assistantBody.messageArticle?.classList.add("error");
      assistantBody.textContent = friendlyError(error.message);
      retrievalLine.textContent = "Consulta no completada";
    }
    if (!responseStored) {
      completeChatTurn(requestChatId, assistantBody.textContent, { contextual: false });
      responseStored = true;
    }
  } finally {
    isStreaming = false;
    activeRequestController = null;
    updateFloatingLayout();
    setBusy(false);
    questionInput.focus();
  }
}

if (stopButton) {
  stopButton.addEventListener("click", () => activeRequestController?.abort());
}

/* ── Events Handlers ────────────────────────────────────── */
chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question) return;
  resetTextarea();
  ask(question);
});

questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});

questionInput.addEventListener("input", () => {
  resizeTextarea();
});

clearButton.addEventListener("click", () => {
  if (activeChatId) {
    deleteChatSession(activeChatId);
  } else {
    resetChatSurface();
  }
});

if (newChatButton) {
  newChatButton.addEventListener("click", startNewChat);
}

profileSelect.addEventListener("change", () => {
  applyProfile();
});

sourceSelect.addEventListener("change", () => {
  if (sourceSelect.value !== "user") {
    selectedUserDoc = null;
    renderUserDocs(lastStatusUserDocs);
  }
  updateSourceUi();
  updateFloatingLayout();
});

if (clearActiveDocBtn) {
  clearActiveDocBtn.addEventListener("click", () => {
    setSelectedUserDoc(null);
  });
}

themeToggle.addEventListener("click", () => {
  const nextTheme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  localStorage.setItem("rag-theme", nextTheme);
  applyTheme(nextTheme);
});

if (uploadForm) {
  uploadForm.addEventListener("submit", (event) => {
    event.preventDefault();
    uploadDocument();
  });
}

// Sidebar Toggle Click
if (sidebarToggle) {
  sidebarToggle.addEventListener("click", () => {
    toggleSidebar();
  });
}

// Close sidebar on mobile when clicking the chat area
chatLog.addEventListener("click", () => {
  if (window.innerWidth <= 768 && !appShell.classList.contains("sidebar-collapsed")) {
    toggleSidebar();
  }
});

// Event Delegation for [data-prompt] (works with suggestions grid)
document.addEventListener("click", (event) => {
  const target = event.target.closest("[data-prompt]");
  if (target) {
    const prompt = target.dataset.prompt;
    if (prompt) {
      questionInput.value = prompt;
      resizeTextarea();
      chatForm.requestSubmit();
    }
  }
});

// Keyboard listener to close sidebar on Escape (on mobile)
window.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && window.innerWidth <= 768 && !appShell.classList.contains("sidebar-collapsed")) {
    toggleSidebar();
  }
});

// Handle window resizing to adjust sidebar states
window.addEventListener("resize", () => {
  if (window.innerWidth > 768) {
    appShell.classList.remove("sidebar-active");
    const isCollapsed = localStorage.getItem("rag-sidebar-collapsed") === "true";
    applySidebarState(isCollapsed);
  } else {
    // Mobile: force collapse on resize
    applySidebarState(true);
  }
  updateFloatingLayout();
  scrollChatToBottom();
});

if (composerContainer && "ResizeObserver" in window) {
  new ResizeObserver(() => {
    updateFloatingLayout();
    scrollChatToBottom();
  }).observe(composerContainer);
}

if (sourceContainer && "ResizeObserver" in window) {
  new ResizeObserver(() => {
    updateFloatingLayout();
    scrollChatToBottom();
  }).observe(sourceContainer);
  sourceContainer.addEventListener("toggle", () => {
    requestAnimationFrame(() => {
      updateFloatingLayout();
      scrollChatToBottom({ force: true });
    });
  });
}

/* ── Initializations ────────────────────────────────────── */
chatSessions = loadChatSessions();
applyTheme(initialTheme());
applySidebarState(initialSidebarState());
const storedActiveChatId = localStorage.getItem(ACTIVE_CHAT_STORAGE_KEY);
const initialChat = chatSessions.find((session) => session.id === storedActiveChatId)
  || chatSessions[0];
if (initialChat) {
  openChatSession(initialChat.id);
} else {
  renderChatHistory();
  checkChatState();
}
applyProfile();
updateSourceUi();
loadStatus();
loadModels();
resizeTextarea();
updateFloatingLayout();
