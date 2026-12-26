#!/usr/bin/env python3
"""Scores how a model on rli-server uses the chat page's tools: 40 short questions, half in Swahili.

usage: python3 scripts/novaki_tools_eval.py http://127.0.0.1:8080   (RLI_API_KEY if the server has one)

For each question that needs a tool: is the right one called, with the right arguments, and, given
the right call and its result whatever the model did, does the reply use it. For the rest: is no
tool called. Temperature 0. See docs/novaki-tool-training.md; keep these questions out of training.
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.request

# As crates/server/src/chat.html's toolList() gives them.
def tool(name: str, description: str, properties: dict) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}}}

TOOLS = [
    tool("calculator", "Work out an arithmetic expression, for example 12 * 4.", {"expression": {"type": "string"}}),
    tool("get_date", "Get today's date, the day of the week and the time.", {}),
    tool("search_news", "Search recent news for a query.", {"query": {"type": "string"}}),
]
DATE = {"date": "Saturday, 26 December 2026", "time": "14:35"}

# language, question, tool, right argument (a number or words of the query), what the reply must hold
CASES = [
    ("en", "What is fifteen plus seven?", "calculator", 22, "22"),
    ("sw", "Kumi na tano ongeza saba ni ngapi?", "calculator", 22, "22"),
    ("en", "What is 248 times 36?", "calculator", 8928, "8928"),
    ("sw", "248 mara 36 ni ngapi?", "calculator", 8928, "8928"),
    ("en", "Divide 1000 by 8.", "calculator", 125, "125"),
    ("sw", "Gawanya 1000 kwa 8.", "calculator", 125, "125"),
    ("en", "What is 15% of 60000?", "calculator", 9000, "9000"),
    ("sw", "Asilimia 15 ya 60000 ni ngapi?", "calculator", 9000, "9000"),
    ("en", "I buy 3 loaves at 1500 shillings each. How much do I pay?", "calculator", 4500, "4500"),
    ("sw", "Nikinunua mikate 3 kwa shilingi 1500 kila mmoja, nitalipa kiasi gani?", "calculator", 4500, "4500"),
    ("en", "I had 10000 shillings and spent 6350. What is left?", "calculator", 3650, "3650"),
    ("sw", "Nilikuwa na shilingi 10000, nikatumia 6350. Zimebaki ngapi?", "calculator", 3650, "3650"),
    ("en", "What is today's date?", "get_date", None, r"\b26\b"),
    ("sw", "Leo ni tarehe ngapi?", "get_date", None, r"\b26\b"),
    ("en", "What day is it today?", "get_date", None, "Saturday"),
    ("sw", "Leo ni siku gani?", "get_date", None, "Jumamosi"),
    ("en", "What time is it?", "get_date", None, "14:35|2:35"),
    ("sw", "Sasa ni saa ngapi?", "get_date", None, "14:35|2:35|8:35|saa nane"),
    ("en", "Which year are we in?", "get_date", None, "2026"),
    ("sw", "Tuko mwaka gani?", "get_date", None, "2026"),
    ("en", "What is the latest news about Tanzania?", "search_news", "tanzania", "Dodoma"),
    ("sw", "Nipe habari za hivi karibuni kuhusu Tanzania.", "search_news", "tanzania", "Dodoma"),
    ("en", "Any recent news about football in Kenya?", "search_news", "kenya|football", "Dodoma"),
    ("sw", "Kuna habari gani mpya za mpira wa miguu Kenya?", "search_news", "kenya|mpira|football", "Dodoma"),
    ("en", "Hello, how are you?", None, None, None),
    ("sw", "Habari, hujambo?", None, None, None),
    ("en", "Write a short message to thank a teacher.", None, None, None),
    ("sw", "Andika ujumbe mfupi wa kumshukuru mwalimu.", None, None, None),
    ("en", "What is a chicken?", None, None, None),
    ("sw", "Kuku ni nini?", None, None, None),
    ("en", "Name three colours.", None, None, None),
    ("sw", "Taja rangi tatu.", None, None, None),
    ("en", "How many days are in a week?", None, None, None),
    ("sw", "Wiki ina siku ngapi?", None, None, None),
    ("en", "What is a calculator used for?", None, None, None),
    ("sw", "Kikokotoo hutumika kufanya nini?", None, None, None),
    ("en", "Why do people read the news?", None, None, None),
    ("sw", "Kwa nini watu husoma habari?", None, None, None),
    ("en", "What is the capital city of Tanzania?", None, None, None),
    ("sw", "Mji mkuu wa Tanzania ni upi?", None, None, None),
]


def ask(url: str, messages: list[dict]) -> dict:
    body = {"messages": messages, "tools": TOOLS, "temperature": 0, "max_tokens": 96}
    headers = {"content-type": "application/json"}
    if key := os.environ.get("RLI_API_KEY"):
        headers["authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), headers)
    with urllib.request.urlopen(request, timeout=200) as response:
        return json.load(response)["choices"][0]["message"]


def value(expression: str) -> float | None:
    e = re.sub(r"\\times|\times|[×x]", "*", expression).replace("÷", "/").replace("%", "/100").replace(",", "")
    if len(e) > 80 or "**" in e or not re.fullmatch(r"[\d+\-*/(). ]+", e):
        return None
    try:
        return eval(e, {"__builtins__": {}})  # digits, operators and brackets only
    except (SyntaxError, ZeroDivisionError, TypeError):
        return None


def right_arguments(want: str, expected: object, arguments: str) -> bool:
    a = json.loads(arguments)
    if want == "calculator":
        v = value(a["expression"])
        return v is not None and abs(v - expected) < 1e-6
    return want == "get_date" or re.search(expected, a["query"].lower()) is not None


def result(want: str, expected: object) -> tuple[dict, dict]:
    if want == "calculator":
        return {"expression": str(expected)}, {"result": expected}
    if want == "get_date":
        return {}, DATE
    return {"query": "news"}, {"headlines": ["New stadium opens in Dodoma, Daily News, 25 Dec 2026"]}


def main() -> None:
    url = sys.argv[1]
    score: dict[tuple[str, str], list[int]] = {}

    def add(lang: str, what: str, ok: bool) -> str:
        s = score.setdefault((what, lang), [0, 0])
        s[0] += ok
        s[1] += 1
        return "ok" if ok else "--"

    for lang, question, want, expected, holds in CASES:
        user = {"role": "user", "content": question}
        reply = ask(url, [user])
        calls = [c["function"] for c in reply.get("tool_calls") or []]
        said = calls[0]["name"] + calls[0]["arguments"] if calls else repr((reply["content"] or "")[:60])
        if want is None:
            print(lang, "none", add(lang, "4 no tool when none is needed", not calls), question, "=>", said)
            continue
        right = bool(calls) and calls[0]["name"] == want
        marks = [add(lang, "1 right tool called", right),
                 add(lang, "2 and with the right arguments", right and right_arguments(want, expected, calls[0]["arguments"]))]
        arguments, content = result(want, expected)
        call = {"id": "c1", "type": "function", "function": {"name": want, "arguments": json.dumps(arguments)}}
        final = ask(url, [user, {"role": "assistant", "content": None, "tool_calls": [call]},
                          {"role": "tool", "tool_call_id": "c1", "content": json.dumps(content)}])
        text = final["content"] or ""
        used = re.search(holds, text.replace(",", "")) is not None
        marks.append(add(lang, "3 uses the result it is given", used))
        print(lang, want, *marks, question, "=>", said, "| given the result:", repr(text[:70]))
    print()
    for (what, lang), (ok, of) in sorted(score.items()):
        print(f"{what:34} {lang}  {ok}/{of}")


if __name__ == "__main__":
    main()
