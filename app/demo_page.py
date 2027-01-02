"""The page at GET /.

One plain HTML page, no framework and no external assets, apart from
the Turnstile script when a site key is configured. It exists so
someone opening the demo URL sees what the gateway does instead of a
404. The visitor key field sends the key with that one request in a
header. It is never stored in the page, in local storage, or anywhere
else, and the field is cleared after each call.
"""
import html
import os


def turnstile_site_key() -> str:
    return os.environ.get("TURNSTILE_SITE_KEY", "")


def turnstile_configured() -> bool:
    # Both halves or neither. A site key without the secret would show
    # a widget the gateway never checks, and a secret without a site
    # key would block demo calls nobody can pass.
    return bool(turnstile_site_key()
                and os.environ.get("TURNSTILE_SECRET_KEY"))


def render() -> str:
    site_key = turnstile_site_key() if turnstile_configured() else ""
    widget = ""
    script = ""
    if site_key:
        widget = (f'<div class="cf-turnstile" '
                  f'data-sitekey="{html.escape(site_key, quote=True)}"></div>')
        script = ('<script src="https://challenges.cloudflare.com/'
                  'turnstile/v0/api.js" async defer></script>')
    return _PAGE.replace("__TURNSTILE_WIDGET__", widget).replace(
        "__TURNSTILE_SCRIPT__", script)


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LLM Gateway demo</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 2rem auto;
         max-width: 42rem; padding: 0 1rem; line-height: 1.5;
         color: #1a1a1a; background: #fff; }
  h1 { font-size: 1.4rem; margin-bottom: .25rem; }
  .sub { color: #555; margin-top: 0; }
  textarea, input, select { width: 100%; box-sizing: border-box;
    padding: .5rem; margin: .25rem 0 .75rem; font: inherit;
    border: 1px solid #bbb; border-radius: 6px; }
  button { padding: .5rem 1.25rem; font: inherit; cursor: pointer;
    border: 1px solid #333; border-radius: 6px; background: #333;
    color: #fff; }
  button:disabled { opacity: .5; cursor: wait; }
  label { font-weight: 600; font-size: .9rem; }
  #answer { white-space: pre-wrap; border: 1px solid #ddd;
    border-radius: 6px; padding: .75rem; min-height: 3rem;
    background: #fafafa; }
  #meta, #status { color: #555; font-size: .9rem; }
  .note { color: #555; font-size: .85rem; }
  a { color: #0645ad; }
</style>
__TURNSTILE_SCRIPT__
</head>
<body>
<h1>LLM Gateway</h1>
<p class="sub">An OpenAI-compatible gateway with virtual keys, budgets,
rate limits, provider failover and a usage ledger. This page talks to
the live demo. The code is on
<a href="https://github.com/Qadoory123/llm-gateway">GitHub</a>.</p>

<p id="status">Loading demo status...</p>

<label for="model">Model</label>
<select id="model">
  <option value="sim-fast">sim-fast (simulator, no quota)</option>
  <option value="demo-fast">demo-fast (real free provider, daily cap)</option>
</select>

<label for="prompt">Prompt</label>
<textarea id="prompt" rows="3">Say hello in one short sentence.</textarea>

<label for="byok-provider">Your own provider key (optional)</label>
<select id="byok-provider">
  <option value="">None, use the demo budget</option>
  <option value="workers_ai">Workers AI</option>
  <option value="groq">Groq</option>
  <option value="openrouter">OpenRouter</option>
</select>
<input id="byok-key" type="password" autocomplete="off"
       placeholder="Sent with this request only, never stored">

__TURNSTILE_WIDGET__

<button id="send">Send</button>
<p id="meta"></p>
<div id="answer"></div>
<p class="note">demo-fast spends from a small daily budget. When it is
gone the simulator answers instead and the page says so. The first
visit after idle time can take about a minute while the free instance
wakes up.</p>

<script>
const $ = id => document.getElementById(id);

async function loadStatus() {
  try {
    const r = await fetch("/demo/status");
    const s = await r.json();
    const parts = [];
    for (const [name, p] of Object.entries(s.providers)) {
      parts.push(name + ": " + (p.configured
        ? p.remaining_today + " of " + p.daily_cap + " demo calls left today"
        : "not configured"));
    }
    $("status").textContent = parts.join(" · ")
      + " · " + s.visitor_daily_cap + " per visitor per day"
      + (s.kill_switch ? " · live calls are switched off" : "");
  } catch (e) {
    $("status").textContent = "Could not load demo status.";
  }
}

$("send").addEventListener("click", async () => {
  const button = $("send");
  button.disabled = true;
  $("meta").textContent = "Waiting...";
  $("answer").textContent = "";
  const headers = {"content-type": "application/json"};
  const provider = $("byok-provider").value;
  const key = $("byok-key").value.trim();
  if (provider && key) {
    headers["x-gateway-byok-provider"] = provider;
    headers["x-gateway-byok-key"] = key;
  }
  const turnstile = document.querySelector(
    'input[name="cf-turnstile-response"]');
  if (turnstile && turnstile.value) {
    headers["x-turnstile-token"] = turnstile.value;
  }
  try {
    const r = await fetch("/v1/chat/completions", {
      method: "POST",
      headers,
      body: JSON.stringify({
        model: $("model").value,
        messages: [{role: "user", content: $("prompt").value}],
      }),
    });
    const body = await r.json();
    if (!r.ok) {
      $("answer").textContent =
        (body.error && body.error.message) || ("HTTP " + r.status);
      $("meta").textContent = "";
    } else {
      $("answer").textContent =
        body.choices[0].message.content || "(empty reply)";
      const g = body.gateway || {};
      let meta = "Served by " + (g.provider || "?") + " · " + body.model
        + " · billing: " + (g.billing_mode || "?");
      if (g.degraded) meta += " · degraded: " + g.degraded;
      const cache = r.headers.get("x-gateway-cache");
      if (cache) meta += " · cache: " + cache;
      $("meta").textContent = meta;
    }
  } catch (e) {
    $("answer").textContent = "Request failed. The free instance may "
      + "still be waking up, try again in a moment.";
    $("meta").textContent = "";
  } finally {
    $("byok-key").value = "";
    button.disabled = false;
    loadStatus();
  }
});

loadStatus();
</script>
</body>
</html>
"""
