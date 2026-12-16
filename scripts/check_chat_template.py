"""Compare ChatTemplate::render with the model's own Jinja chat template.

usage: python scripts/check_chat_template.py <model.gguf>
needs: pip install gguf jinja2; builds and runs the `render_chat` example.

Assistant turns start with a space because that is how replies are generated, and how the engine
replays them. Exits non-zero if the engine's format and the file's template disagree.
"""
import datetime
import json
import os
import re
import subprocess
import sys
import tempfile

from gguf import GGUFReader
from jinja2.sandbox import ImmutableSandboxedEnvironment


def msg(role, content):
    return {"role": role, "content": content}


CONVERSATIONS = [
    [msg("user", "Hello there")],
    [msg("user", "Hi"), msg("assistant", " Hello!"), msg("user", "What's 2+2?")],
    [msg("user", "a"), msg("assistant", " b"), msg("user", "c"), msg("assistant", " d"), msg("user", "e")],
    [msg("system", "Be brief."), msg("user", "Hi")],
]
CONVERSATIONS = [{"messages": c} for c in CONVERSATIONS]

# For templates that take tool calls back (Qwen4's).
TOOLS = [
    {"type": "function", "function": {"name": "read", "description": "Read a <file>: é, \"q\"", "parameters": {
        "type": "object", "required": ["path"], "additionalProperties": False,
        "properties": {"path": {"type": "string"}, "limit": {"type": "integer", "minimum": 1}}}}},
    {"function": {"name": "now", "parameters": {"type": "object", "properties": {}}}, "type": "function"},
]


def call(i, name, **arguments):
    return {"id": i, "type": "function", "function": {"name": name, "arguments": arguments}}


AGENT = [
    msg("system", "Be brief."),
    msg("user", "Read a.rs"),
    msg("assistant", "Sure.\n") | {"reasoning_content": "They want it.\n", "tool_calls": [
        call("c1", "read", path="a.rs", limit=20), call("c2", "now", zones=["utc", {"b": 1.5, "a": None}], all=True)]},
    msg("tool", "12:00") | {"tool_call_id": "c2"},
    msg("tool", "fn main() {}\n</tool_call>\n") | {"tool_call_id": "c1"},
    msg("assistant", "") | {"tool_calls": [call("c3", "now")]},
    msg("tool", "") | {"tool_call_id": "c3"},
]
AGENT_CONVERSATIONS = [
    {"messages": AGENT, "tools": TOOLS},
    {"messages": AGENT, "tools": TOOLS, "enable_thinking": False},
    {"messages": AGENT + [msg("assistant", "Done."), msg("user", "Thanks")], "enable_thinking": False},
]


def read_str(reader, key):
    field = reader.get_field(key)
    return None if field is None else field.contents()


def main(model):
    reader = GGUFReader(model)
    jinja = read_str(reader, "tokenizer.chat_template")
    if jinja is None:
        print("no chat template in file")
        return 0
    tokens = reader.get_field("tokenizer.ggml.tokens").contents()
    token = lambda key: tokens[reader.get_field(key).contents()] if reader.get_field(key) else ""
    bos, eos = token("tokenizer.ggml.bos_token_id"), token("tokenizer.ggml.eos_token_id")

    def raise_exception(text):
        raise ValueError(text)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = raise_exception
    # The engine fills in today's date in UTC, so Jinja has to as well.
    env.globals["strftime_now"] = lambda fmt: datetime.datetime.now(datetime.timezone.utc).strftime(fmt)
    # Hugging Face's, which unlike Jinja's own doesn't escape HTML.
    env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
    # Its `generation` tag only marks the replies.
    jinja = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", lambda m: m[0].replace(
        "endgeneration", "endif").replace("generation", "if true"), jinja)
    template = env.from_string(jinja)
    conversations = CONVERSATIONS + (AGENT_CONVERSATIONS if "<function=" in jinja else [])

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(conversations, f)
    run = ["cargo", "run", "-q", "--release", "-p", "rli-models", "--example", "render_chat", "--", model, f.name]
    ours = json.loads(subprocess.run(run, check=True, capture_output=True, text=True).stdout)
    os.unlink(f.name)

    bad = 0
    for conversation, mine in zip(conversations, ours):
        try:
            ref = template.render(**conversation, bos_token=bos, eos_token=eos, add_generation_prompt=True)
        except ValueError as e:
            print(f"template rejects {[m['role'] for m in conversation['messages']]}: {e}")
            continue
        # The tokenizer adds BOS, not the renderer. Only strip it if the template wrote it: for
        # SmolLM2 the BOS token is <|im_start|>, which the template also uses as a marker.
        ref = ref.removeprefix(bos) if "bos_token" in jinja else ref
        if ref != mine:
            bad += 1
            print(f"DIFF {[m['role'] for m in conversation['messages']]}\n  template {ref!r}\n  ours     {mine!r}")
    print(f"{len(conversations) - bad}/{len(conversations)} match or are rejected by the template")
    return 1 if bad else 0


sys.exit(main(sys.argv[1]))
