// Shared UI state, browser persistence, and a tiny event bus.
//
// Chats are kept by whoever `usePersistence` names: the signed-in user's
// history on the server (history.js), or, with accounts off, this browser's
// localStorage. Every localStorage access is wrapped: storage can be blocked
// (private windows, strict settings) and the page must still work, just
// without history.

const CHATS_KEY = "huddle.chats";
const SIDEBAR_KEY = "huddle.showSidebar";
const API_KEY_KEY = "huddle.apiKey";

export const MOBILE_BREAKPOINT = 768;

function read(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    return raw === null ? fallback : JSON.parse(raw);
  } catch {
    return fallback;
  }
}

function write(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Storage unavailable or full: the chat still works for this page load.
  }
}

export const isMobile = () => window.innerWidth < MOBILE_BREAKPOINT;

export const state = {
  node: "",
  // /api/auth/config, and who is signed in (null with accounts off).
  accounts: null,
  user: null,
  health: null,
  // Every PC's models: { file, node, node_id, size, local }.
  models: [],
  loaded: null,
  // A model still loading somewhere in the cluster, and who is serving.
  loading: null,
  head: null,
  headId: null,
  switching: null,
  switchingOn: null,
  chats: read(CHATS_KEY, []),
  current: null,
  route: { name: "home" },
  temporary: false,
  prompt: "",
  // Replies streaming right now, by chat id: { messageId, controller }. One
  // per chat, so a reply in one chat keeps its Stop button while another runs.
  generating: new Map(),
  showSidebar: isMobile() ? false : read(SIDEBAR_KEY, true),
  chatsOpen: true,
  showControls: false,
  apiKey: read(API_KEY_KEY, null),
};

const listeners = new Map();

export function on(event, fn) {
  if (!listeners.has(event)) listeners.set(event, new Set());
  listeners.get(event).add(fn);
}

export function emit(event, detail) {
  for (const fn of listeners.get(event) ?? []) fn(detail);
}

export const nowSeconds = () => Math.floor(Date.now() / 1000);

export const newId = () =>
  crypto.randomUUID?.() ?? `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;

// Without accounts every change rewrites the whole list, as it always has.
let persistence = {
  save: () => write(CHATS_KEY, state.chats),
  remove: () => write(CHATS_KEY, state.chats),
};

/** Keep chats somewhere else: `{ save(chat), remove(id) }`. */
export function usePersistence(next) {
  persistence = next;
}

/** Chats this browser kept before its user signed in. */
export function localChats() {
  return read(CHATS_KEY, []);
}

export function clearLocalChats() {
  try {
    localStorage.removeItem(CHATS_KEY);
  } catch {
    // Nothing to clear if storage is unavailable.
  }
}

/** Persist a chat without moving it in the list, e.g. after a Controls change. */
export function saveChat(chat) {
  if (!chat || chat.temporary || !state.chats.includes(chat)) return;
  persistence.save(chat);
}

/** Persist a chat after it changed. Temporary chats never touch storage. */
export function touchChat(chat) {
  if (chat.temporary) return;
  chat.updated_at = nowSeconds();
  if (!state.chats.includes(chat)) state.chats.unshift(chat);
  state.chats.sort((a, b) => b.updated_at - a.updated_at);
  persistence.save(chat);
  emit("chats");
}

export function deleteChat(id) {
  // A reply still streaming into it would save the chat again when it ends.
  state.generating.get(id)?.controller.abort();
  state.chats = state.chats.filter((chat) => chat.id !== id);
  persistence.remove(id);
  emit("chats");
}

export function renameChat(id, title) {
  const chat = state.chats.find((c) => c.id === id);
  if (!chat || !title.trim()) return;
  chat.title = title.trim();
  persistence.save(chat);
  emit("chats");
}

export function setShowSidebar(show) {
  state.showSidebar = show;
  if (!isMobile()) write(SIDEBAR_KEY, show);
  emit("sidebar");
}

export function setApiKey(key) {
  state.apiKey = key;
  write(API_KEY_KEY, key);
}

/** Open WebUI's getTimeRange: the sidebar and search group chats by these. */
export function timeRange(timestamp) {
  const now = new Date();
  const date = new Date(timestamp * 1000);
  const diffDays = (now.getTime() - date.getTime()) / (1000 * 3600 * 24);
  const sameMonth = now.getFullYear() === date.getFullYear() && now.getMonth() === date.getMonth();
  if (sameMonth && now.getDate() === date.getDate()) return "Today";
  if (sameMonth && now.getDate() - date.getDate() === 1) return "Yesterday";
  if (diffDays <= 7) return "Previous 7 days";
  if (diffDays <= 30) return "Previous 30 days";
  if (now.getFullYear() === date.getFullYear()) {
    return date.toLocaleString("default", { month: "long" });
  }
  return date.getFullYear().toString();
}

/** A model file name as the UI shows it. */
export const displayName = (file) => (file ? file.replace(/\.gguf$/i, "") : "");

const SAFE_ID = /^[A-Za-z0-9_-]{1,100}$/;

/**
 * Make chats read from storage or the server safe to show and continue.
 *
 * - A reply that was still streaming when the page closed is saved with
 *   `done: false`, and would show as a loading skeleton forever with no way to
 *   retry it. Nothing is streaming at load, so every such reply was cut off.
 * - Message ids go into HTML attributes and selectors unescaped; one that is
 *   not a plain id (hand-edited, imported) is replaced.
 * - Params are numbers, or null for the model's default.
 */
export function settleLoadedChats(loaded) {
  if (!Array.isArray(loaded)) return [];
  const chats = loaded.filter((chat) => chat && typeof chat === "object" && typeof chat.id === "string");
  for (const chat of chats) {
    if (!Array.isArray(chat.messages)) chat.messages = [];
    for (const message of chat.messages) {
      if (typeof message.id !== "string" || !SAFE_ID.test(message.id)) message.id = newId();
      if (message.role === "assistant" && message.done === false) {
        message.done = true;
        message.error ??= "Interrupted: the page was closed before this reply finished.";
      }
    }
    if (chat.params && typeof chat.params === "object") {
      for (const [key, value] of Object.entries(chat.params)) {
        if (value === null) continue;
        const number = Number(value);
        if (Number.isFinite(number)) chat.params[key] = number;
        else delete chat.params[key];
      }
    }
  }
  return chats;
}

state.chats = settleLoadedChats(state.chats);
