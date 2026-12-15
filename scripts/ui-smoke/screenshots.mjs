// Take the README's web UI screenshots in headless Chrome.
//
//   node scripts/ui-smoke/screenshots.mjs <chrome binary> [base url] [out dir]
//
// Start a fresh server first with scripts/ui-smoke/serve-fake.sh (it creates
// the first account). The replies are the fake llama-server's fixed text and
// the cluster is one node with a synthetic GPU inventory: these pictures show
// the interface, not a real cluster. Needs Node 22+ and Chrome or Chromium.
import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [chromePath, base = "http://127.0.0.1:8765", outDir = "docs/img"] = process.argv.slice(2);
if (!chromePath) {
  console.error("usage: node screenshots.mjs <chrome binary> [base url] [out dir]");
  process.exit(2);
}
const port = 9333 + Math.floor(Math.random() * 500);
const profile = mkdtempSync(join(tmpdir(), "huddle-shots-"));
const chrome = spawn(chromePath, [
  "--headless=new",
  `--remote-debugging-port=${port}`,
  `--user-data-dir=${profile}`,
  "--no-first-run",
  "--disable-extensions",
  ...(process.env.UI_SMOKE_NO_SANDBOX ? ["--no-sandbox"] : []),
  "about:blank",
]);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const finish = (code) => {
  chrome.kill();
  setTimeout(() => {
    rmSync(profile, { recursive: true, force: true });
    process.exit(code);
  }, 500);
};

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
  finish(2);
}
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((resolve) => ws.addEventListener("open", resolve));
let nextId = 1;
const pending = new Map();
ws.addEventListener("message", (event) => {
  const msg = JSON.parse(event.data);
  if (msg.id && pending.has(msg.id)) {
    pending.get(msg.id)(msg);
    pending.delete(msg.id);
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
  if (reply.result.exceptionDetails) throw new Error(reply.result.exceptionDetails.text);
  return reply.result.result.value;
};
const until = async (expression, timeout = 10000) => {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    if (await evaluate(expression).catch(() => false)) return true;
    await sleep(200);
  }
  throw new Error(`timed out waiting for: ${expression}`);
};
const shoot = async (name) => {
  await sleep(600);
  const { result } = await send("Page.captureScreenshot", { format: "png" });
  const bytes = Buffer.from(result.data, "base64");
  writeFileSync(join(outDir, name), bytes);
  console.log(`${name}: ${Math.round(bytes.length / 1024)} KB`);
};

try {
  mkdirSync(outDir, { recursive: true });
  await send("Page.enable");
  await send("Runtime.enable");
  await send("Emulation.setDeviceMetricsOverride", { width: 1200, height: 720, deviceScaleFactor: 1, mobile: false });

  await send("Page.navigate", { url: `${base}/ui/` });
  await until(`!!document.querySelector('.auth-form[data-mode="signup"]')`);
  await evaluate(`(() => {
    const form = document.querySelector('.auth-form');
    const values = {name: 'Demo', email: 'demo@huddle.test', password: 'correct horse battery'};
    for (const [name, value] of Object.entries(values)) form.querySelector('[name="' + name + '"]').value = value;
    form.querySelector('.auth-submit').click();
  })()`);
  await until(`!!document.getElementById('chat-input')`);
  await until(`import('/ui/store.js').then(s => !!s.state.loaded)`);

  await evaluate(`(() => {
    const input = document.getElementById('chat-input');
    input.value = 'Say hello to the cluster.';
    input.dispatchEvent(new Event('input', {bubbles: true}));
    input.focus();
  })()`);
  await send("Input.dispatchKeyEvent", { type: "keyDown", key: "Enter", code: "Enter", windowsVirtualKeyCode: 13, text: "\r" });
  await send("Input.dispatchKeyEvent", { type: "keyUp", key: "Enter", code: "Enter", windowsVirtualKeyCode: 13 });
  await until(`[...document.querySelectorAll('.response-content')].some(e => e.textContent.includes('huddle fake response'))`);
  await shoot("chat.png");

  await send("Page.navigate", { url: `${base}/ui/#/cluster` });
  await until(`(document.getElementById('chat-container')?.innerText.length ?? 0) > 50`);
  await sleep(1500); // let the page poll once so GPU bars and layers fill in
  // The page shows this PC's real address; a published picture should not.
  await evaluate(`(() => {
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    for (let node; (node = walker.nextNode()); ) {
      node.textContent = node.textContent.replace(/\\b\\d{1,3}(\\.\\d{1,3}){3}\\b/g, "192.168.0.x");
    }
  })()`);
  await shoot("cluster.png");
  finish(0);
} catch (error) {
  console.error(error.message);
  finish(1);
}
