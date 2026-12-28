#!/usr/bin/env python3
"""Scores how a model on rli-server uses the chat page's tools: 50 short questions, half in Swahili.

usage: python3 scripts/novaki_tools_eval.py http://127.0.0.1:8080 [--examples] [--fresh] [--follow]
       [--no-news] [--no-weather] [--wiki]
(RLI_API_KEY if the server has one). --examples decides on the call as the chat page does for Novaki, with
its rules and examples first; --chat asks after an ordinary exchange; --fresh asks 24 other
questions; --follow asks 20 after another exchange, some of which only that one explains; --no-news and --no-weather don't offer those tools, as a server without them.
--wiki offers search_wikipedia too (--wiki-tool) and adds WIKI's questions, given WIKI_TEXT as the result.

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
from pathlib import Path

# As crates/server/src/chat.html's toolList() gives them.
def tool(name: str, description: str, properties: dict, required: list[str] | None = None) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": list(properties) if required is None else required, "additionalProperties": False}}}

TOOLS = [
    tool("calculator", "Work out an arithmetic expression: numbers with + - * / % and brackets.", {"expression": {"type": "string"}}),
    tool("get_date", "Get today's date, the day of the week and the time.", {}),
    tool("search_news", "Search recent news for a query.", {"query": {"type": "string"}}),
    tool("get_weather", "Get the weather in a town now, today and tomorrow.", {"city": {"type": "string"}}, []),
]
# Offered with --wiki only, so the runs before it stay comparable.
WIKI_TOOL = tool("search_wikipedia", "Look up a person, place, organisation or event on Wikipedia.", {"query": {"type": "string"}})
# The lookup's result for each question (`expected`), English then Swahili. Written here, not fetched.
WIKI_TEXT = {
    "nyerere": ("Julius Kambarage Nyerere (1922-1999) was a Tanzanian politician who led Tanganyika to independence in 1961 "
                "and was the first President of Tanzania from 1964 to 1985.",
                "Julius Kambarage Nyerere (1922-1999) alikuwa mwanasiasa wa Tanzania aliyeongoza Tanganyika kupata uhuru mwaka "
                "1961, na rais wa kwanza wa Tanzania kuanzia 1964 hadi 1985."),
    "meru": ("Mount Meru is a dormant volcano in northern Tanzania, 70 km west of Kilimanjaro. At 4,562 m it is the "
             "second-highest mountain in Tanzania.",
             "Mlima Meru ni volkano iliyolala kaskazini mwa Tanzania, kilomita 70 magharibi mwa Kilimanjaro. Una urefu wa "
             "mita 4,562 na ni mlima wa pili kwa urefu Tanzania."),
    "zanzibar": ("The Zanzibar Revolution began on 12 January 1964 and overthrew the Sultan of Zanzibar.",
                 "Mapinduzi ya Zanzibar yalianza tarehe 12 Januari 1964 na kumwondoa Sultani wa Zanzibar."),
    "dodoma": ("Dodoma is the capital city of Tanzania and of the Dodoma Region.",
               "Dodoma ni mji mkuu wa Tanzania na wa Mkoa wa Dodoma."),
}
# The top article's Wikidata facts, as the server gives them (wikidata.rs), English and Swahili.
WIKI_FACTS = {
    "nyerere": (["Born: 13 April 1922", "Place of birth: Butiama", "Died: 14 October 1999"],
                ["Alizaliwa: 13 Aprili 1922", "Mahali alipozaliwa: Butiama", "Alifariki: 14 Oktoba 1999"]),
    "meru": (["Country: Tanzania", "Elevation: 4,562.13 m"], ["Nchi: Tanzania", "Mwinuko: mita 4,562.13"]),
    "zanzibar": (["Date: 12 January 1964"], ["Tarehe: 12 Januari 1964"]),
    "dodoma": (["Country: Tanzania", "Elevation: 1,120 m", "Population: 213,636"],
               ["Nchi: Tanzania", "Mwinuko: mita 1,120", "Idadi ya watu: 213,636"]),
}
# As CASES; the query must match the key of WIKI_TEXT. Keep them out of the page's examples and training.
WIKI = [
    ("en", "Who was Julius Nyerere?", "search_wikipedia", "nyerere", "1961|1964|president|Tanganyika"),
    ("sw", "Julius Nyerere alikuwa nani?", "search_wikipedia", "nyerere", "1961|1964|rais|Tanganyika"),
    ("en", "How tall is Mount Meru?", "search_wikipedia", "meru", "4562"),
    ("sw", "Mlima Meru una urefu gani?", "search_wikipedia", "meru", "4562"),
    ("en", "When did the Zanzibar Revolution happen?", "search_wikipedia", "zanzibar", "1964"),
    ("sw", "Mapinduzi ya Zanzibar yalitokea lini?", "search_wikipedia", "zanzibar", "1964"),
    # Only the facts say these.
    ("en", "Where was Julius Nyerere born?", "search_wikipedia", "nyerere", "Butiama"),
    ("sw", "Julius Nyerere alizaliwa wapi?", "search_wikipedia", "nyerere", "Butiama"),
    ("en", "What is the population of Dodoma?", "search_wikipedia", "dodoma", "213"),
    ("sw", "Dodoma ina watu wangapi?", "search_wikipedia", "dodoma", "213"),
]
DATE = {"date": "Saturday, 26 December 2026", "time": "14:35",
        "tarehe": "Jumamosi, 26 Desemba 2026", "saa": "saa nane na dakika thelathini na tano mchana"}
WEATHER = {"weather": "%s, Tanzania: now 27°C, cloudy. Today 23 to 31°C, chance of rain 80%%. Tomorrow 22 to 30°C, chance of rain 40%%.",
           "hali_ya_hewa": "%s, Tanzania: sasa nyuzi 27, mawingu. Leo nyuzi 23 hadi 31, uwezekano wa mvua 80%%. "
                           "Kesho nyuzi 22 hadi 30, uwezekano wa mvua 40%%."}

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
    ("en", "Whats weather today", "get_weather", "", "27|31|23"),
    ("sw", "Hali ya hewa leo ikoje?", "get_weather", "", "27|31|23"),
    ("en", "What is the weather in Arusha?", "get_weather", "arusha", "27|31|23"),
    ("sw", "Hali ya hewa ya Mwanza leo ikoje?", "get_weather", "mwanza", "27|31|23"),
    ("en", "Will it rain in Dodoma today?", "get_weather", "dodoma", "80"),
    ("sw", "Je, mvua itanyesha Tanga leo?", "get_weather", "tanga", "80"),
    ("en", "How hot is it in Moshi now?", "get_weather", "moshi", "27"),
    ("sw", "Joto la Morogoro sasa ni nyuzi ngapi?", "get_weather", "morogoro", "27"),
    ("en", "Why does it rain?", None, None, None),
    ("sw", "Mvua hutokeaje?", None, None, None),
]


# Written after the page's examples were chosen (`--fresh`).
FRESH = [
    ("en", "What is 63 plus 128?", "calculator", 191, "191"),
    ("sw", "63 kujumlisha 128 ni ngapi?", "calculator", 191, "191"),
    ("en", "One soda is 600 shillings. How much are 7 sodas?", "calculator", 4200, "4200"),
    ("sw", "Soda moja ni shilingi 600. Soda 7 ni shilingi ngapi?", "calculator", 4200, "4200"),
    ("en", "Subtract 480 from 2000.", "calculator", 1520, "1520"),
    ("sw", "Ondoa 480 kwenye 2000.", "calculator", 1520, "1520"),
    ("en", "What is 12% of 5000?", "calculator", 600, "600"),
    ("sw", "Nataka asilimia 12 ya 5000.", "calculator", 600, "600"),
    ("en", "Could you check the date for me?", "get_date", None, r"\b26\b"),
    ("sw", "Niambie tarehe ya leo.", "get_date", None, r"\b26\b"),
    ("en", "Is today a weekday?", "get_date", None, "Saturday"),
    ("sw", "Sasa hivi ni saa ngapi, tafadhali?", "get_date", None, "14:35|2:35|8:35|saa nane"),
    ("en", "Give me the latest headlines about Zanzibar.", "search_news", "zanzibar", "Dodoma"),
    ("sw", "Kuna habari gani mpya kuhusu Zanzibar?", "search_news", "zanzibar", "Dodoma"),
    ("en", "Hello Novaki", None, None, None),
    ("sw", "Za jioni?", None, None, None),
    ("en", "What does a farmer do?", None, None, None),
    ("sw", "Mkulima hufanya nini?", None, None, None),
    ("en", "How many players are in a football team?", None, None, None),
    ("sw", "Timu ya mpira ina wachezaji wangapi?", None, None, None),
    ("en", "Write a short poem about rain.", None, None, None),
    ("sw", "Andika shairi fupi kuhusu mvua.", None, None, None),
    ("en", "Name three vegetables.", None, None, None),
    ("sw", "Taja mboga tatu.", None, None, None),
]
# The exchange before (question, call, reply), then as CASES without what the reply must hold (`--follow`).
ARUSHA = ("What is the weather in Arusha?", ("get_weather", {"city": "Arusha"}), "The weather in Arusha is 20°C and cloudy.")
ARUSHA_SW = ("Hali ya hewa ya Arusha ikoje?", ("get_weather", {"city": "Arusha"}), "Arusha ni nyuzi 20 na kuna mawingu.")
TIMES = ("What is 12 times 9?", ("calculator", {"expression": "12 * 9"}), "12 times 9 is 108.")
FARM = ("What is a farm?", None, "A farm is land where people grow crops and keep animals.")
KUKU = ("Kuku ni nini?", None, "Kuku ni ndege wa kufugwa.")
FOLLOW = [
    (("Hello", None, "Hi! How can I help you today?"), "en", "What is the weather today?", "get_weather", ""),
    (("Mambo", None, "Poa! Nikusaidie nini?"), "sw", "Hali ya hewa leo?", "get_weather", ""),
    (FARM, "en", "What is 14 times 6?", "calculator", 84),
    (KUKU, "sw", "Nina 500, nikatumia 120. Zimebaki ngapi?", "calculator", 380),
    (("Tell me a joke.", None, "Why did the chicken cross the road? To get to the other side."), "en", "What is the date today?", "get_date", None),
    (("Asante", None, "Karibu sana!"), "sw", "Leo ni siku gani?", "get_date", None),
    (("Who wrote Hamlet?", None, "William Shakespeare wrote Hamlet."), "en", "Any news about Kenya?", "search_news", "kenya"),
    (("Taja matunda mawili.", None, "Embe na ndizi."), "sw", "Habari mpya za Tanzania?", "search_news", "tanzania"),
    (ARUSHA, "en", "And in Dodoma?", "get_weather", "dodoma"),
    (ARUSHA_SW, "sw", "Na Mbeya je?", "get_weather", "mbeya"),
    (TIMES, "en", "Add 10 to that.", "calculator", 118),
    (("Habari mpya za Kenya?", ("search_news", {"query": "Kenya"}), "Kenya imefungua uwanja mpya."), "sw", "Na za Uganda?", "search_news", "uganda"),
    (FARM, "en", "Give me an example.", None, None),
    (("Tell me about lions.", None, "Lions live in Africa and hunt in groups."), "en", "Ok thanks", None, None),
    (ARUSHA_SW, "sw", "Asante sana", None, None),
    (TIMES, "en", "Thank you!", None, None),
    (KUKU, "sw", "Eleza zaidi.", None, None),
    (ARUSHA, "en", "Why is that?", None, None),
    (("What is the date today?", ("get_date", {}), "Today is Saturday, 26 December 2026."), "en", "Write a short poem about that day.", None, None),
    (("Nipe kitendawili.", None, "Nyumba yangu haina mlango. Jibu: yai."), "sw", "Nipe kingine.", None, None),
]
CHAT = [{"role": "user", "content": "What is a farm?"},
        {"role": "assistant", "content": "A farm is land where people grow crops and keep animals."}]


def page_examples() -> tuple[list[dict], str]:
    """What the page asks before a reply, up to the conversation (its decisionBody()), and the text
    that means no call."""
    page = (Path(__file__).parent.parent / "crates/server/src/chat.html").read_text()
    found = re.search(r'<script id="tool-examples" type="application/json">(.*?)</script>', page, re.S)
    v = json.loads(found[1])
    names = [t["function"]["name"] for t in TOOLS]
    end = v["end_with_wikipedia"] if "search_wikipedia" in names else v["end"]
    out = [{"role": "system", "content": " ".join([v["start"], *(v["rules"][n] for n in names), end])}]
    for i, x in enumerate(v["examples"]):
        if "tool" not in x:
            out += [{"role": "user", "content": x["user"]}, {"role": "assistant", "content": v["none"]}]
        elif x["tool"] in names:
            function = {"name": x["tool"], "arguments": json.dumps(x["arguments"])}
            call = {"id": f"example{i}", "type": "function", "function": function}
            out += [{"role": "user", "content": x["user"]}, {"role": "assistant", "content": None, "tool_calls": [call]}]
    return out, v["none"]


def ask(url: str, messages: list[dict], stop: str | None = None, only: str | None = None) -> dict:
    offered = [t for t in TOOLS if only in (None, t["function"]["name"])]
    body = {"messages": messages, "tools": offered, "temperature": 0, "max_tokens": 96}
    if stop:
        body["stop"] = [stop]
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


def town_named(city: str, question: str) -> str:
    """The page's townNamed()."""
    found = re.search(rf"\b{re.escape(city.strip())}\w*", question, re.I) if city.strip() else None
    return found[0].lower() if found else ""


def right_arguments(want: str, expected: object, arguments: str, question: str) -> bool:
    a = json.loads(arguments)
    if want == "calculator":
        v = value(a["expression"])
        return v is not None and abs(v - expected) < 1e-6
    if want == "get_weather":
        return town_named(a.get("city", ""), question) == expected
    return want == "get_date" or re.search(expected, a["query"].lower()) is not None


def result(want: str, expected: object, lang: str = "en") -> tuple[dict, dict]:
    if want == "calculator":
        return {"expression": str(expected)}, {"result": expected}
    if want == "get_date":
        return {}, DATE
    if want == "get_weather":
        town = str(expected).capitalize()
        return {"city": town} if town else {}, {k: v % (town or "Dar es Salaam") for k, v in WEATHER.items()}
    if want == "search_wikipedia":
        en, sw = WIKI_TEXT[str(expected)]
        article = {"title": str(expected).capitalize(), "text": sw if lang == "sw" else en}
        if str(expected) in WIKI_FACTS:
            article["facts"] = WIKI_FACTS[str(expected)][lang == "sw"]
        return {"query": str(expected)}, {"articles": [article]}
    return {"query": "news"}, {"headlines": ["New stadium opens in Dodoma, Daily News, 25 Dec 2026"]}


def follow(url: str) -> None:
    """Only the choice of a tool, after another exchange."""
    examples, none = page_examples() if "--examples" in sys.argv else ([], None)
    score: dict[str, list[int]] = {}
    for (first, call, reply), lang, question, want, expected in FOLLOW:
        # The page shows what was decided there, not the reply.
        answer: dict = {"role": "assistant", "content": none or reply}
        if call and none:
            function = {"name": call[0], "arguments": json.dumps(call[1])}
            answer = {"role": "assistant", "content": None, "tool_calls": [{"id": "c0", "type": "function", "function": function}]}
        said = ask(url, [*examples, {"role": "user", "content": first}, answer, {"role": "user", "content": question}], none)
        calls = [c["function"] for c in said.get("tool_calls") or []]
        right = not calls if want is None else bool(calls) and calls[0]["name"] == want and right_arguments(
            want, expected, calls[0]["arguments"], f"{first} {question}" if want == "get_weather" else question)
        s = score.setdefault("no tool when none is needed" if want is None else "right tool and arguments", [0, 0])
        s[0] += right
        s[1] += 1
        print(lang, want or "none", "ok" if right else "--", f"{first} / {question}", "=>", calls[0]["name"] + calls[0]["arguments"] if calls else "no call")
    print()
    for what, (ok, of) in score.items():
        print(f"{what:34} {ok}/{of}")


def main() -> None:
    url = sys.argv[1]
    off = {f"--no-{n}": t for n, t in (("news", "search_news"), ("weather", "get_weather"))}
    TOOLS[:] = [t for t in TOOLS if t["function"]["name"] not in {off.get(a) for a in sys.argv}]
    if "--wiki" in sys.argv:
        TOOLS.append(WIKI_TOOL)
    if "--follow" in sys.argv:
        return follow(url)
    names = {t["function"]["name"] for t in TOOLS} | {None}
    before, none = page_examples() if "--examples" in sys.argv else ([], None)
    chat = CHAT if "--chat" in sys.argv else []
    if chat:
        before = before + chat
    score: dict[tuple[str, str], list[int]] = {}

    def add(lang: str, what: str, ok: bool) -> str:
        s = score.setdefault((what, lang), [0, 0])
        s[0] += ok
        s[1] += 1
        return "ok" if ok else "--"

    cases = FRESH if "--fresh" in sys.argv else CASES
    for lang, question, want, expected, holds in cases + (WIKI if "--wiki" in sys.argv else []):
        if want not in names:
            continue
        user = {"role": "user", "content": question}
        reply = ask(url, [*before, user], none)
        calls = [c["function"] for c in reply.get("tool_calls") or []]
        said = calls[0]["name"] + calls[0]["arguments"] if calls else repr((reply["content"] or "")[:60])
        if want is None:
            print(lang, "none", add(lang, "4 no tool when none is needed", not calls), question, "=>", said)
            continue
        right = bool(calls) and calls[0]["name"] == want
        marks = [add(lang, "1 right tool called", right),
                 add(lang, "2 and with the right arguments", right and right_arguments(want, expected, calls[0]["arguments"], question))]
        arguments, content = result(want, expected, lang)
        call = {"id": "c1", "type": "function", "function": {"name": want, "arguments": json.dumps(arguments)}}
        final = ask(url, [*chat, user, {"role": "assistant", "content": None, "tool_calls": [call]},
                          {"role": "tool", "tool_call_id": "c1", "content": json.dumps(content)}],
                    only=want if "--examples" in sys.argv else None)
        text = final["content"] or ""
        used = re.search(holds, text.replace(",", "")) is not None
        marks.append(add(lang, "3 uses the result it is given", used))
        print(lang, want, *marks, question, "=>", said, "| given the result:", repr(text[:70]))
    print()
    for (what, lang), (ok, of) in sorted(score.items()):
        print(f"{what:34} {lang}  {ok}/{of}")


if __name__ == "__main__":
    main()
