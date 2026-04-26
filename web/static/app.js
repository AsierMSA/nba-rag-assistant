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
const themeToggle = document.querySelector("#themeToggle");
const profileHint = document.querySelector("#profileHint");

const PROFILE_PRESETS = {
  fast: {
    model: "qwen2.5:1.5b",
    topK: 2,
    maxChunkChars: 320,
    maxPredict: 120,
    numCtx: 1024,
    rerank: false,
    hint: "Respuesta corta y rapida con el modelo ligero.",
  },
  normal: {
    model: "gemma3:4b",
    topK: 3,
    maxChunkChars: 520,
    maxPredict: 280,
    numCtx: 2048,
    rerank: false,
    hint: "Equilibrio entre precision, contexto y tiempo.",
  },
  precise: {
    model: "gemma3:4b",
    topK: 5,
    maxChunkChars: 780,
    maxPredict: 560,
    numCtx: 3072,
    rerank: false,
    hint: "Mas fuentes y contexto para preguntas complejas.",
  },
};

function activeProfile() {
  return PROFILE_PRESETS[profileSelect.value] ?? PROFILE_PRESETS.normal;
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
}

function initialTheme() {
  const saved = localStorage.getItem("rag-theme");
  if (saved === "dark" || saved === "light") {
    return saved;
  }
  return "light";
}

function addMessage(role, text = "") {
  const article = document.createElement("article");
  article.className = `message ${role}`;
  const body = document.createElement("div");
  body.className = "message-body markdown-body";
  if (role === "assistant" && typeof marked !== "undefined") {
    body.innerHTML = marked.parse(text);
  } else {
    body.textContent = text;
  }
  article.appendChild(body);
  chatLog.appendChild(article);
  chatLog.scrollTop = chatLog.scrollHeight;
  body.messageArticle = article;
  return body;
}

function setThinking(body, text = "Pensando") {
  body.textContent = text;
  body.classList.add("thinking");
}

function clearThinking(body) {
  body.classList.remove("thinking");
}

function setBusy(isBusy) {
  sendButton.disabled = isBusy;
  questionInput.disabled = isBusy;
  sendButton.querySelector("span:last-child").textContent = isBusy ? "Pensando" : "Enviar";
}

function renderSources(contexts = []) {
  sourceRail.replaceChildren();
  const sourceContainer = document.getElementById("sourceContainer");
  const sourceCount = document.getElementById("sourceCount");
  if (!contexts.length) {
    if (sourceContainer) sourceContainer.style.display = "none";
    return;
  }
  if (sourceContainer) {
    sourceContainer.style.display = "block";
    if (sourceCount) sourceCount.textContent = contexts.length;
  }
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
}

function formatDuration(seconds) {
  const safeSeconds = Number.isFinite(seconds) ? Math.max(0, seconds) : 0;
  if (safeSeconds < 1) {
    return "menos de 1 segundo";
  }
  const rounded = Math.round(safeSeconds);
  return `${rounded} ${rounded === 1 ? "segundo" : "segundos"}`;
}

function renderAnswerFooter(body, contexts = [], timings = {}) {
  const article = body.messageArticle || body.closest(".message");
  if (!article || article.querySelector(".answer-footer")) {
    return;
  }

  const elapsedSeconds = timings.elapsed_seconds ?? 0;
  const retrievalSeconds = timings.retrieval_seconds ?? null;
  const generationSeconds = timings.generation_seconds ?? null;
  const footer = document.createElement("footer");
  footer.className = "answer-footer";

  const timing = document.createElement("div");
  timing.className = "answer-timing";
  const timingParts = [`Total ${formatDuration(elapsedSeconds)}`];
  if (retrievalSeconds !== null) timingParts.push(`busqueda ${formatDuration(retrievalSeconds)}`);
  if (generationSeconds !== null) timingParts.push(`respuesta ${formatDuration(generationSeconds)}`);
  timing.textContent = timingParts.join(" · ");
  footer.appendChild(timing);

  const sourceList = document.createElement("div");
  sourceList.className = "answer-sources";
  const sourceTitle = document.createElement("strong");
  sourceTitle.textContent = "Fuentes";
  sourceList.appendChild(sourceTitle);

  if (!contexts.length) {
    const empty = document.createElement("span");
    empty.textContent = "Sin fuentes recuperadas";
    sourceList.appendChild(empty);
  } else {
    const list = document.createElement("ol");
    for (const context of contexts) {
      const item = document.createElement("li");
      item.textContent = `[Fuente ${context.index}] ${context.source_file}, p. ${context.page_start}-${context.page_end}`;
      list.appendChild(item);
    }
    sourceList.appendChild(list);
  }

  footer.appendChild(sourceList);
  article.appendChild(footer);
  chatLog.scrollTop = chatLog.scrollHeight;
}

function renderStatus(data) {
  const chunkCount = data.chunk_count ?? 0;
  const qdrantCount = data.qdrant_count ?? 0;
  const documentCount = data.document_count ?? 0;
  const backend = data.vector_backend === "qdrant" ? "Qdrant" : "SQLite";
  const usingQdrant = data.vector_backend === "qdrant" && data.qdrant_count != null;
  const visibleChunks = usingQdrant ? qdrantCount : chunkCount;
  statusLine.textContent = `Indice: ${backend} (${visibleChunks} chunks)`;
  indexStats.replaceChildren();

  const total = document.createElement("div");
  total.className = "stat-line";
  total.innerHTML = `<strong>${backend}</strong><span>${visibleChunks} chunks</span>`;
  indexStats.appendChild(total);

  const local = document.createElement("div");
  local.className = "stat-line";
  local.innerHTML = usingQdrant
    ? `<strong>${documentCount} docs metadata</strong><span>SQLite respaldo</span>`
    : `<strong>${documentCount} docs SQLite</strong><span>${chunkCount} chunks</span>`;
  indexStats.appendChild(local);

  const runtime = data.ollama_runtime ?? {};
  const acceleration = data.acceleration ?? {};
  const accel = document.createElement("div");
  accel.className = "stat-line runtime-line";
  const accelTitle = document.createElement("strong");
  accelTitle.textContent = "Aceleracion";
  const accelMode = document.createElement("span");
  accelMode.textContent = acceleration.safe_mode ? "Auto seguro" : `num_gpu=${acceleration.configured_num_gpu}`;
  const accelNote = document.createElement("small");
  accelNote.textContent = acceleration.summary ?? "Ollama en configuracion local";
  accel.append(accelTitle, accelMode, accelNote);
  indexStats.appendChild(accel);

  const params = document.createElement("div");
  params.className = "stat-line runtime-line";
  const paramsTitle = document.createElement("strong");
  paramsTitle.textContent = "Ollama";
  const paramsThreads = document.createElement("span");
  paramsThreads.textContent = `${runtime.num_thread ?? "-"} hilos`;
  const paramsNote = document.createElement("small");
  const translationMode = runtime.query_translation ? "trad ON" : "trad OFF";
  paramsNote.textContent = `ctx ${runtime.num_ctx ?? "-"} · salida ${runtime.num_predict ?? "-"} · keep ${runtime.keep_alive ?? "-"} · ${translationMode}`;
  params.append(paramsTitle, paramsThreads, paramsNote);
  indexStats.appendChild(params);

  const sourceRows = usingQdrant && data.qdrant_sources?.length
    ? data.qdrant_sources
    : data.sources ?? [];
  for (const source of sourceRows) {
    const row = document.createElement("div");
    row.className = "source-chip";
    const name = document.createElement("strong");
    name.textContent = source.source_file;
    const chunks = document.createElement("span");
    const model = document.createElement("small");
    chunks.textContent = `${source.chunks} chunks`;
    model.textContent = source.embedding_model ?? "";
    row.append(name, chunks, model);
    indexStats.appendChild(row);
  }
}

async function loadStatus() {
  try {
    const response = await fetch("/api/status");
    renderStatus(await response.json());
  } catch (error) {
    statusLine.textContent = "Indice: no disponible";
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
    mode: modeSelect.value,
    responseProfile: profileSelect.value,
    source: sourceSelect.value,
    topK: Number(topKInput.value),
    maxChunkChars: Number(chunkInput.value),
    maxPredict: profile.maxPredict,
    numCtx: profile.numCtx,
    model: modelInput.value.trim(),
    embeddingModel: embeddingInput.value.trim(),
    enableRerank: modeSelect.value !== "context" && rerankInput.checked,
  };
}

function updateMeta(meta) {
  const source = meta.source_preference || "auto";
  const model = meta.model ? ` · ${meta.model}` : "";
  const retrieval = meta.retrieval_seconds != null ? ` · busqueda ${formatDuration(meta.retrieval_seconds)}` : "";
  retrievalLine.textContent = `${source} · ${meta.total_chunks} chunks${model}${retrieval}`;
  renderSources(meta.contexts);
}

async function ask(question) {
  addMessage("user", question);
  const assistantBody = addMessage("assistant", "");
  setThinking(assistantBody);
  sourceRail.replaceChildren();
  const sourceContainer = document.getElementById("sourceContainer");
  if (sourceContainer) sourceContainer.style.display = "none";
  setBusy(true);

  try {
    const response = await fetch("/api/ask-stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payloadFor(question)),
    });
    if (!response.body) {
      throw new Error("Respuesta sin streaming.");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let answer = "";
    let currentMeta = { contexts: [] };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop();

      for (const line of lines) {
        if (!line.trim()) continue;
        const event = JSON.parse(line);
        if (event.type === "meta") {
          currentMeta = event;
          updateMeta(event);
          if (event.mode === "context") {
            clearThinking(assistantBody);
            assistantBody.textContent = "Fuentes recuperadas.";
          } else if (!answer) {
            setThinking(assistantBody);
          }
        } else if (event.type === "token") {
          answer += event.token;
          clearThinking(assistantBody);
          if (typeof marked !== "undefined") {
            assistantBody.innerHTML = marked.parse(answer);
          } else {
            assistantBody.textContent = answer;
          }
          chatLog.scrollTop = chatLog.scrollHeight;
        } else if (event.type === "error") {
          clearThinking(assistantBody);
          assistantBody.parentElement.classList.add("error");
          assistantBody.textContent = event.message;
          renderAnswerFooter(
            assistantBody,
            currentMeta.contexts ?? [],
            event,
          );
        } else if (event.type === "done") {
          renderAnswerFooter(
            assistantBody,
            currentMeta.contexts ?? [],
            event,
          );
        }
      }
    }

    if (!assistantBody.textContent.trim()) {
      assistantBody.textContent = "Sin respuesta.";
    }
  } catch (error) {
    assistantBody.parentElement.classList.add("error");
    assistantBody.textContent = error.message;
  } finally {
    setBusy(false);
    questionInput.focus();
  }
}

chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question) return;
  questionInput.value = "";
  ask(question);
});

questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    chatForm.requestSubmit();
  }
});

clearButton.addEventListener("click", () => {
  chatLog.replaceChildren();
  sourceRail.replaceChildren();
  const sourceContainer = document.getElementById("sourceContainer");
  if (sourceContainer) sourceContainer.style.display = "none";
  retrievalLine.textContent = "Sesion local";
  addMessage("assistant", "Listo. Pregunta por reglas NBA o CBA y te doy una respuesta con fuentes verificables.");
});

profileSelect.addEventListener("change", () => {
  applyProfile();
});

themeToggle.addEventListener("click", () => {
  const nextTheme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  localStorage.setItem("rag-theme", nextTheme);
  applyTheme(nextTheme);
});

document.querySelectorAll("[data-prompt]").forEach((button) => {
  button.addEventListener("click", () => {
    questionInput.value = button.dataset.prompt;
    chatForm.requestSubmit();
  });
});

applyTheme(initialTheme());
applyProfile();
loadStatus();
loadModels();
