// frontend/app.js

const chatArea = document.getElementById("chat-area");
const input = document.getElementById("message-input");
const sendBtn = document.getElementById("send-button");

// Must match your .env APP_API_KEY (for local dev)
const API_KEY = "chatbot-123";

// Conversation id for memory
let conversationId =
  (globalThis.crypto && crypto.randomUUID)
    ? crypto.randomUUID()
    : `conv_${Date.now()}_${Math.random().toString(16).slice(2)}`;

function scrollToBottom() {
  chatArea.scrollTop = chatArea.scrollHeight;
}

function createMessageContainer(role) {
  const wrap = document.createElement("div");
  wrap.className = `msg ${role}`;

  const label = document.createElement("div");
  label.className = "msg-label";
  label.textContent = role === "assistant" ? "Assistant" :
                      role === "user" ? "You" :
                      role === "error" ? "Error" :
                      role;

  const body = document.createElement("div");
  body.className = "msg-body";

  wrap.appendChild(label);
  wrap.appendChild(body);
  return { wrap, body };
}

function addTextMessage(role, text) {
  const { wrap, body } = createMessageContainer(role);
  body.textContent = text ?? "";
  chatArea.appendChild(wrap);
  scrollToBottom();
}

function cleanAnswer(text) {
  if (!text) return "";
  // Remove leading "Answer:" label if your prompt still produces it
  return String(text).replace(/^\s*answer:\s*/i, "").trim();
}

function addAssistantResponse(data) {
  // Answer
  const { wrap, body } = createMessageContainer("assistant");
  body.textContent = cleanAnswer(data.answer ?? "(no answer returned)");

  // Evidence (if backend provides data.evidence as list of strings)
  if (Array.isArray(data.evidence) && data.evidence.length) {
    const details = document.createElement("details");
    details.className = "msg-details";

    const summary = document.createElement("summary");
    summary.textContent = "Evidence";
    details.appendChild(summary);

    const ul = document.createElement("ul");
    for (const ev of data.evidence) {
      const li = document.createElement("li");
      li.textContent = ev;
      ul.appendChild(li);
    }
    details.appendChild(ul);
    wrap.appendChild(details);
  }

  // Citations
  if (Array.isArray(data.citations) && data.citations.length) {
    const details = document.createElement("details");
    details.className = "msg-details";

    const summary = document.createElement("summary");
    summary.textContent = "Citations";
    details.appendChild(summary);

    const ul = document.createElement("ul");
    data.citations.forEach((c, i) => {
      const parts = [];
      if (c?.source) parts.push(c.source);
      if (c?.page !== null && c?.page !== undefined) parts.push(`page ${c.page}`);
      if (c?.section) parts.push(`section: ${c.section}`);

      const li = document.createElement("li");
      li.textContent = `[${i + 1}] ${parts.join(" | ")}`;
      ul.appendChild(li);
    });

    details.appendChild(ul);
    wrap.appendChild(details);
  }

  chatArea.appendChild(wrap);
  scrollToBottom();
}

async function sendMessage() {
  const text = input.value.trim();
  if (!text) return;

  addTextMessage("user", text);
  input.value = "";
  sendBtn.disabled = true;

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-api-key": API_KEY,
      },
      body: JSON.stringify({
        conversation_id: conversationId,
        message: text,
        user_id: "demo_user",
        channel: "web",
      }),
    });

    const data = await res.json().catch(() => ({}));

    if (!res.ok) {
      addTextMessage("error", `HTTP ${res.status}: ${JSON.stringify(data)}`);
      return;
    }

    addAssistantResponse(data);
  } catch (e) {
    addTextMessage("error", String(e));
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
}

sendBtn.addEventListener("click", sendMessage);
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter") sendMessage();
});