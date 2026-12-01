// Drive Huddle's web UI in headless Chrome and check it behaves.
//
//   node scripts/ui-smoke/check.mjs <chrome binary> [base url]
//
// Start a server first with scripts/ui-smoke/serve-fake.sh (a fresh one: the
// check creates the first account). Needs Node 22+ (built-in WebSocket) and
// Chrome or Chromium; nothing else, and no npm packages.
//
// It reports every console error, uncaught exception and Content-Security-
// Policy violation, and checks behaviour that only a browser can show: the
// page renders under the CSP, sign-up and chat work end to end with a streamed
// reply, model output cannot load remote images, dialogs respect the keyboard,
// interrupted replies are settled, deletes stick, and focus is visible.
// Exit code 0 only if every check passed and nothing unexpected was logged.
import { spawn } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [chromePath, base = "http://127.0.0.1:8765"] = process.argv.slice(2);
if (!chromePath) {
  console.error("usage: node check.mjs <chrome binary> [base url]");
  process.exit(2);
}
const port = 9333 + Math.floor(Math.random() * 500);
const profile = mkdtempSync(join(tmpdir(), "huddle-ui-smoke-"));
const chrome = spawn(chromePath, [
  "--headless=new",
  `--remote-debugging-port=${port}`,
  `--user-data-dir=${profile}`,
  "--no-first-run",
  "--no-default-browser-check",
  "--disable-extensions",
  // CI runners restrict the user namespaces Chrome's sandbox needs.
  ...(process.env.UI_SMOKE_NO_SANDBOX ? ["--no-sandbox"] : []),
  "about:blank",
]);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

let targets = [];
for (let i = 0; i < 75 && !targets.some((t) => t.type === "page"); i++) {
  try {
    targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  } catch {
    await sleep(200);
  }
}
const page = targets.find((t) => t.type === "page");
if (!page) {
  console.error("Chrome did not start");
  chrome.kill();
  process.exit(2);
}
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((resolve) => ws.addEventListener("open", resolve));

let nextId = 1;
const pending = new Map();
const problems = [];
ws.addEventListener("message", (event) => {
  const msg = JSON.parse(event.data);
  if (msg.id && pending.has(msg.id)) {
    pending.get(msg.id)(msg);
    pending.delete(msg.id);
  } else if (msg.method === "Runtime.exceptionThrown") {
    const details = msg.params.exceptionDetails;
    problems.push(`exception: ${details.exception?.description ?? details.text}`);
  } else if (msg.method === "Runtime.consoleAPICalled" && ["error", "warning"].includes(msg.params.type)) {
    problems.push(`console.${msg.params.type}: ${msg.params.args.map((a) => a.value ?? a.description).join(" ")}`);
  } else if (msg.method === "Log.entryAdded" && ["error", "warning"].includes(msg.params.entry.level)) {
    problems.push(`log(${msg.params.entry.source}): ${msg.params.entry.text} ${msg.params.entry.url ?? ""}`);
  }
});
const send = (method, params = {}) =>
  new Promise((resolve) => {
    const id = nextId++;
    pending.set(id, resolve);
    ws.send(JSON.stringify({ id, method, params }));
  });
const evaluate = async (expression) => {
  const reply = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
  if (reply.result.exceptionDetails) {
    throw new Error(reply.result.exceptionDetails.exception?.description ?? expression);
  }
  return reply.result.result.value;
};
const key = async (name) => {
  const code = name === "Enter" ? 13 : 9;
  const text = name === "Enter" ? "\r" : "";
  await send("Input.dispatchKeyEvent", { type: "keyDown", key: name, code: name, windowsVirtualKeyCode: code, text });
  await send("Input.dispatchKeyEvent", { type: "keyUp", key: name, code: name, windowsVirtualKeyCode: code });
};
const results = [];
const check = (name, ok, detail = "") =>
  results.push(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? `  (${detail})` : ""}`);
const until = async (expression, timeout = 8000) => {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    if (await evaluate(expression).catch(() => false)) return true;
    await sleep(200);
  }
  return false;
};

await send("Runtime.enable");
await send("Log.enable");
await send("Page.enable");

try {
  // The first visit: no account exists, so the page offers to create one.
  await send("Page.navigate", { url: `${base}/ui/` });
  check("page renders a sign-up form", await until(`!!document.querySelector('.auth-form[data-mode="signup"]')`));

  // The first account, from this PC: loopback needs no setup code.
  await evaluate(`(() => {
    const form = document.querySelector('.auth-form');
    const values = {name: 'UI Smoke', email: 'smoke@huddle.test', password: 'correct horse battery'};
    for (const [name, value] of Object.entries(values)) form.querySelector('[name="' + name + '"]').value = value;
    form.querySelector('.auth-submit').click();
  })()`);
  check("signed in to the chat screen", await until(`!!document.getElementById('chat-input')`));
  // The page asks which model is loaded after it renders; until it knows, it
  // (rightly) refuses to send.
  check("the page knows a model is loaded", await until(`import('/ui/store.js').then(s => !!s.state.loaded)`));

  // A prompt, and the fake model's streamed reply.
  await evaluate(`(() => {
    const input = document.getElementById('chat-input');
    input.value = 'hello from the smoke check';
    input.dispatchEvent(new Event('input', {bubbles: true}));
    input.focus();
  })()`);
  await key("Enter");
  const replied = await until(`[...document.querySelectorAll('.response-content')].some(e => e.textContent.includes('huddle fake response'))`);
  check("a streamed reply rendered", replied);
  check("no loading skeleton left behind", await evaluate(`!document.querySelector('.response-content [class*=skeleton]')`));

  // Model output: remote images become links, links do not leak the referrer.
  const md = await evaluate(`import('/ui/markdown.js').then(m => m.renderMarkdown('![pic](https://evil.example/x.png?d=secret) [site](https://example.com)'))`);
  check("a remote image in model output is not loaded", !md.includes("<img"));
  check("links carry noopener noreferrer", md.includes('rel="noopener noreferrer nofollow"'));
  const inline = await evaluate(`import('/ui/markdown.js').then(m => m.renderMarkdown('![dot](data:image/png;base64,iVBORw0KGgo=)'))`);
  check("an inline data: image still renders", inline.includes("<img"));

  // Chats loaded from storage are settled before they are shown.
  const settled = JSON.parse(
    await evaluate(`import('/ui/store.js').then(s => JSON.stringify(s.settleLoadedChats([
      {id: 'a', messages: [{id: 'm"1', role: 'assistant', content: '', done: false}],
       params: {temperature: '0.5', max_tokens: 'lots', top_p: null}},
      null, 'junk'
    ])))`)
  );
  const [chat] = settled;
  check("junk chat entries are dropped", settled.length === 1);
  check("an interrupted reply is finished with a reason", chat.messages[0].done && /Interrupted/.test(chat.messages[0].error));
  check("an unsafe message id is replaced", /^[A-Za-z0-9_-]+$/.test(chat.messages[0].id));
  check("params become numbers or are dropped", chat.params.temperature === 0.5 && !("max_tokens" in chat.params));

  // Dialogs: Enter on Cancel cancels, Enter on Confirm confirms.
  await evaluate(`import('/ui/ui.js').then(u => { window.__first = u.confirmDialog({title: 'Delete?', message: 'm'}); })`);
  await until(`!!document.querySelector('.dialog-panel')`);
  check("a dialog is labelled by its title", await evaluate(`!!document.getElementById(document.querySelector('.dialog-panel').getAttribute('aria-labelledby'))`));
  await evaluate(`document.querySelector('.dialog-cancel').focus()`);
  await key("Enter");
  await sleep(300);
  check("Enter on Cancel cancels", (await evaluate(`window.__first`)) === false);
  await evaluate(`import('/ui/ui.js').then(u => { window.__second = u.confirmDialog({title: 'Delete?', message: 'm'}); })`);
  await until(`!!document.querySelector('.dialog-panel')`);
  await key("Enter");
  await sleep(300);
  check("Enter on Confirm confirms", (await evaluate(`window.__second`)) === true);

  // A deleted chat stays deleted.
  const chatId = await evaluate(`location.hash.replace('#/c/', '')`);
  if (chatId) {
    await evaluate(`import('/ui/store.js').then(s => s.deleteChat(${JSON.stringify(chatId)}))`);
    await sleep(1500);
  }
  const ids = await evaluate(`fetch('/api/chats').then(r => r.json()).then(c => c.map(x => x.id))`);
  check("a deleted chat is gone from the server", Boolean(chatId) && !ids.includes(chatId));

  // Keyboard focus is visible.
  await send("Page.reload");
  await until(`!!document.getElementById('chat-input')`);
  let outline = "none";
  for (let i = 0; i < 12 && outline === "none"; i++) {
    await key("Tab");
    outline = await evaluate(`document.activeElement.tagName === 'BUTTON' ? getComputedStyle(document.activeElement).outlineStyle : 'none'`);
  }
  check("a button reached with Tab shows a focus outline", outline !== "none", outline);

  // The other screens render under the CSP as well.
  for (const route of ["#/cluster", "#/workspace", "#/admin"]) {
    await send("Page.navigate", { url: `${base}/ui/${route}` });
    check(`${route} renders`, await until(`(document.getElementById('chat-container')?.innerText.length ?? 0) > 0`));
  }
} catch (error) {
  check("the check ran to the end", false, error.message);
}

// Asking who is signed in before anyone is answers 401: that is the design.
const expected = (p) => /status of 401/.test(p) && /\/api\/auth\/me/.test(p);
const csp = problems.filter((p) => /Content Security Policy|Refused to/i.test(p));
const other = problems.filter((p) => !csp.includes(p) && !expected(p));
for (const line of results) console.log(line);
console.log(`\nCSP violations: ${csp.length}`);
for (const p of csp) console.log(`  ${p}`);
console.log(`Unexpected console errors, warnings or exceptions: ${other.length}`);
for (const p of other) console.log(`  ${p}`);

ws.close();
chrome.kill();
await sleep(500);
rmSync(profile, { recursive: true, force: true });
process.exit(results.some((r) => r.startsWith("FAIL")) || csp.length || other.length ? 1 : 0);
