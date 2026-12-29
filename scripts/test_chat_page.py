"""The chat page's attached files and sign-in, in headless Chrome against a stand-in server.

usage: python3 scripts/test_chat_page.py [--shot out.png]   (Python 3.10 or newer)
CHROME is the browser to run, if not the usual one on a Mac.
"""
import base64, io, json, os, subprocess, sys, tempfile, threading, zipfile
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
PAGE = (Path(__file__).parent.parent / "crates/server/src/chat.html").read_text()
PAGE = PAGE.replace("https://accounts.google.com/gsi/client", "gsi.js")
for key, value in {"NAME": "Novaki", "LOGO": "", "ICON": "", "BRAND": '{"preview": "Early.", "tasks": []}'}.items():
    PAGE = PAGE.replace(f"@@{key}@@", value)

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
DOCUMENT = f"""<?xml version="1.0"?><w:document xmlns:w="{W}" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"><w:body>
<w:p><w:pPr><w:tabs><w:tab/></w:tabs></w:pPr><w:r><w:t>Habari </w:t></w:r><w:r><w:t>za Zoë &amp; Ali</w:t><w:tab/><w:t>x</w:t></w:r></w:p>
<w:p><w:r><mc:AlternateContent><mc:Choice><w:t>once</w:t></mc:Choice><mc:Fallback><w:t>twice</w:t></mc:Fallback></mc:AlternateContent><w:delText>gone</w:delText></w:r></w:p>
<w:tbl><w:tr><w:tc><w:p><w:r><w:t>rice</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>2800</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>"""


def archive(names, method):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", method) as z:
        for name, text in names.items():
            z.writestr(name, text)
    return out.getvalue()


FILES = {
    "note.txt": ("text/plain", "Kikao ni Ijumaa.\r\nNeema.".encode()),
    "second.md": ("", b"# Two"),
    "old.csv": ("text/csv", "café,1".encode("cp1252")),
    "wide.txt": ("text/plain", "naïve".encode("utf-16")),
    "long.txt": ("text/plain", b"word " * 4000),
    "digits.csv": ("text/csv", b"12345678," * 1000),
    "letter.docx": ("", archive({"[Content_Types].xml": "<a/>", "word/document.xml": DOCUMENT}, zipfile.ZIP_DEFLATED)),
    "stored.docx": ("", archive({"word/document.xml": DOCUMENT}, zipfile.ZIP_STORED)),
    "sheet.xlsx": ("", archive({"xl/workbook.xml": "<a/>"}, zipfile.ZIP_DEFLATED)),
    "broken.docx": ("", b"PK\x03\x04" + b"\0" * 200),
    "scan.pdf": ("application/pdf", b"%PDF-1.7\n"),
    "photo.png": ("image/png", b"\x89PNG\r\n\x1a\n\0\0"),
    "app.bin": ("", b"\0\1\2\3"),
    "empty.txt": ("text/plain", b"  \n"),
}

# Each runs in its own page; `requests` holds the chat requests the page made.
CASES = {
    "text file and its question": """
        $("tools").checked = true;
        await pick("note.txt"); eq(chips(), ["note.txt"]); eq($("input").placeholder, "Ask about the file");
        eq($("action").disabled, true);
        await ask("Lini?");
        eq(sent(0), 'note.txt:\\n\"\"\"\\nKikao ni Ijumaa.\\nNeema.\\n\"\"\"\\n\\nLini?');
        eq(requests.length, 1); // No request to decide on tools.
        eq(chips(), []); eq($("input").placeholder, "Message Novaki");
        eq(document.querySelector(".turn.user .name").textContent, "note.txt");
        eq(document.querySelector(".turn.user .body").textContent, "Lini?");
        await ask("Asante"); // The file goes along with the next question, still without tools.
        eq(requests.length, 2); eq(requests[1].messages[0].content.includes("Ijumaa"), true); eq(sent(1), "Asante");
        newChat(); await ask("Mambo"); eq(requests.length, 4); eq(requests[2].tools.length > 0, true);""",
    "tools are off until chosen": """
        const stored = (v) => { localStorage.setItem("rli-chat-settings", JSON.stringify(v)); loadSettings(); return $("tools").checked; };
        eq($("tools").checked, false); await ask("Mambo"); eq(requests.length, 1); eq(requests[0].tools, undefined);
        eq(stored({ tools: true }), false); eq(stored({ changed: 2, tools: false }), false);
        $("tools").checked = true; saveSettings(); loadSettings(); eq($("tools").checked, true);
        await ask("Leo ni lini?"); eq(requests.length, 3); eq(requests[1].tools.length > 0, true);""",
    "saved, reopened, edited": """
        await pick("note.txt"); await ask("Lini?");
        const id = chatId; newChat(); eq(turns.length, 0); await openChat(id);
        eq(turns[0].files[0].text, "Kikao ni Ijumaa.\\nNeema."); eq(document.querySelector(".turn.user .name").textContent, "note.txt");
        editLast(); eq(chips(), ["note.txt"]); eq($("input").value, "Lini?");
        $("attached").querySelector("button").click(); eq(chips(), []); eq($("attached").hidden, true);""",
    "word files": """
        const want = "Habari za Zoë & Ali\\tx\\nonce\\nrice | 2800";
        for (const name of ["letter.docx", "stored.docx"]) { attached = []; await pick(name); eq(attached[0]?.text, want); }""",
    "encodings": """
        await pick("old.csv", "wide.txt", "second.md"); eq(attached.map((f) => f.text), ["café,1", "naïve", "# Two"]);""",
    "refused files": """
        for (const [name, says] of [["photo.png", "can't see pictures"], ["scan.pdf", "PDF files aren't supported"], ["app.bin", "isn't a text or Word"],
          ["sheet.xlsx", "isn't a text or Word"], ["broken.docx", "isn't a text or Word"], ["empty.txt", "has no text"]]) {
          await pick(name); eq(chips(), []); eq([name, $("attach-note").textContent.includes(says)], [name, true]); eq($("attach-note").hidden, false);
        }
        await pick("note.txt"); eq($("attach-note").hidden, true);""",
    "long files are cut": """
        await pick("long.txt"); eq(attached[0].part, 40); eq(attached[0].text.length, 8192); eq(chips(), ["long.txtfirst 40% only"]);
        await pick("note.txt"); eq(chips().length, 1); eq($("attach-note").textContent.includes("no room"), true);
        attached = []; await pick("digits.csv"); eq(attached[0].text.length, 2048);""",
    "clipboard": """
        paste(["note.txt"]); await settled(); eq(chips(), ["note.txt"]);
        paste(["photo.png"]); await settled(); eq($("attach-note").textContent.includes("can't see pictures"), true);
        $("attach-note").hidden = true;
        eq(paste(["photo.png"], "Cells copied from Excel"), false); await settled(); eq($("attach-note").hidden, true);
        eq(paste([], "words"), false);
        eq(paste(["photo.png"], "photo.png"), true); await settled(); eq($("attach-note").hidden, false);""",
    "drag and drop": """
        const over = new DragEvent("dragover", { dataTransfer: carry(["second.md"]), bubbles: true, cancelable: true });
        document.body.dispatchEvent(over); eq(over.defaultPrevented, true); eq($("app").classList.contains("dropping"), true);
        document.body.dispatchEvent(new DragEvent("drop", { dataTransfer: carry(["second.md"]), bubbles: true, cancelable: true }));
        await settled(); eq(chips(), ["second.md"]); eq($("app").classList.contains("dropping"), false);""",
    "names and text stay text": """
        attach([new File(["<img src=x onerror=alert(1)>"], "<b>x</b>.txt")]); await settled(); await ask("Hi");
        eq(document.querySelector(".turn.user .name").textContent, "<b>x</b>.txt"); eq(document.querySelector("#log img, .name b"), null);""",
}

# With Google sign-in; the page starts signed out.
TOKEN = "x." + base64.urlsafe_b64encode(b'{"exp": 4102444800, "email": "a@b.c"}').decode().rstrip("=") + ".x"
GSI = """window.google = { accounts: { id: { initialize(o) { window.signIn = async () => { o.callback({ credential: "%s" }); await new Promise((r) => setTimeout(r, 100)); }; },
  renderButton(node) { node.textContent = "Google"; }, prompt() {}, disableAutoSelect() {} } } };""" % TOKEN
SIGN_IN_CASES = {
    "signed out, then in": """
        eq(seen(), ["login"]); eq($("login-button").textContent, "Google"); eq($("preview-dialog").open, false);
        await signIn(); eq(seen(), ["composer"]); eq($("starters").textContent, ""); eq($("preview-dialog").open, true); eq($("input").disabled, false);""",
    "notice read before signing in": """
        $("login-about").click(); eq($("preview-dialog").open, true); $("preview-dialog").close(); await settled();
        await signIn(); eq($("preview-dialog").open, false);""",
    "sign-in runs out during a chat": """
        await signIn(); $("preview-dialog").close(); addUserTurn("Habari"); $("input").value = "half"; signInAgain();
        eq(seen(), ["signin-card", "composer"]); eq($("input").value, "half"); eq(turns.length, 1); eq($("action").disabled, true);
        await signIn(); eq(seen(), ["composer"]); eq($("input").value, "half");""",
    "signing out leaves nothing": """
        await signIn(); $("preview-dialog").close(); await pick("note.txt"); $("input").value = "private"; signOut(); await settled();
        eq(seen(), ["login"]); eq([$("input").value, attached.length, turns.length], ["", 0, 0]); eq(localStorage.getItem("rli-google-id-token"), null);""",
}
BLOCKED_CASES = {"Google's script blocked": """await settled(); eq(seen(), ["login"]); eq($("login-error").hidden, false);"""}

DRIVER = """<script>(async () => {
  const requests = [], files = FILES;
  const real = window.fetch;
  window.fetch = (path, options) => { if (String(path).includes("chat/completions")) requests.push(JSON.parse(options.body)); return real(path, options); };
  const until = async (test) => { for (let n = 0; !test(); n += 1) { if (n > 400) throw new Error("waited too long for " + test); await new Promise((r) => setTimeout(r, 10)); } };
  const eq = (a, b) => { if (JSON.stringify(a) !== JSON.stringify(b)) throw new Error(JSON.stringify(a) + " is not " + JSON.stringify(b)); };
  const file = (name) => new File([Uint8Array.from(atob(files[name][1]), (c) => c.charCodeAt(0))], name, { type: files[name][0] });
  const carry = (names, text) => { const d = new DataTransfer(); names.forEach((n) => d.items.add(file(n))); if (text) d.setData("text/plain", text); return d; };
  const settled = async () => { await new Promise((r) => setTimeout(r, 20)); await until(() => reading === 0); };
  const pick = async (...names) => { const i = $("attach-input"); i.files = carry(names).files; i.dispatchEvent(new Event("change")); await settled(); };
  const paste = (names, text) => { const e = new ClipboardEvent("paste", { clipboardData: carry(names, text), bubbles: true, cancelable: true }); input.dispatchEvent(e); return e.defaultPrevented; };
  const chips = () => [...$("attached").children].map((c) => c.textContent);
  const ask = async (text) => { input.value = text; input.dispatchEvent(new Event("input")); const n = turns.length; $("composer").requestSubmit(); await until(() => !controller && turns.length === n + 2); };
  const sent = (n) => requests[n].messages.at(-1).content;
  const seen = () => ["login", "signin-card", "composer"].filter((id) => !$(id).hidden && getComputedStyle($(id)).visibility === "visible");
  let result = "ok";
  try { await until(() => ready && (!signInNeeded || window.google || !$("login-error").hidden)); CASE } catch (e) { result = String(e.stack ?? e).slice(0, 400); }
  await real("result", { method: "POST", body: result });
})();</script>"""


def run(case, shot=None, google=False, blocked=False):
    encoded = {n: [t, base64.b64encode(b).decode()] for n, (t, b) in FILES.items()}
    page = PAGE.replace("</body>", DRIVER.replace("FILES", json.dumps(encoded), 1).replace("CASE", case, 1) + "</body>").encode()
    done, result = threading.Event(), []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body, kind="application/json"):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.reply(page, "text/html; charset=utf-8")
            elif self.path == "/gsi.js" and not blocked:
                self.reply(GSI.encode(), "text/javascript")
            elif self.path == "/gsi.js" or (google and "models" in self.path and TOKEN not in self.headers.get("Authorization", "")):
                self.send_response(404 if "gsi" in self.path else 401)
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif "models" in self.path:
                self.reply({"data": [{"id": "novaki", "max_model_len": 4096, "tools": True, "tool_examples": True}]})
            else:
                self.reply({"google_client_id": "id" if google else None, "api_key": False, "history": False, "wiki": True})

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
            if "result" in self.path:
                self.reply({})
                result.append(body)
                return done.set()
            usage = {"prompt_tokens": 5, "completion_tokens": 5}
            timings = {"prompt_n": 5, "prompt_ms": 1, "predicted_ms": 1}
            if not json.loads(body).get("stream"):
                return self.reply({"choices": [{"message": {"content": "NONE"}}], "usage": usage, "timings": timings})
            events = [{"choices": [{"delta": {"content": f"Reply {len(body)}."}}]}, {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                      {"choices": [], "usage": usage, "timings": timings}]
            self.reply(("".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n").encode(), "text/event-stream")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        args = [CHROME, "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={profile}"]
        args += [f"--screenshot={shot}", "--window-size=900,700", "--virtual-time-budget=20000"] if shot else ["--remote-debugging-port=0"]
        browser = subprocess.Popen([*args, f"http://127.0.0.1:{server.server_port}/"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            if shot:
                browser.wait(30)
            else:
                done.wait(30)
        finally:
            browser.terminate()
            browser.wait()
            server.shutdown()
    return result[0] if result else "no answer from the page in 30 s"


if __name__ == "__main__":
    if sys.argv[1:2] == ["--shot"]:
        run("""await pick("note.txt"); await ask("Kikao ni lini?"); await pick("long.txt", "letter.docx", "photo.png");""", sys.argv[2])
        sys.exit()
    with ThreadPoolExecutor(3) as pool:
        jobs = {name: pool.submit(run, case) for name, case in CASES.items()}
        jobs |= {name: pool.submit(run, case, google=True) for name, case in SIGN_IN_CASES.items()}
        jobs |= {name: pool.submit(run, case, google=True, blocked=True) for name, case in BLOCKED_CASES.items()}
        results = {name: job.result() for name, job in jobs.items()}
    for name, result in results.items():
        print(f"{'ok  ' if result == 'ok' else 'FAIL'} {name}{'' if result == 'ok' else ': ' + result}")
    sys.exit(any(r != "ok" for r in results.values()))
