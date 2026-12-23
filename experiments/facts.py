"""Invented topics. Every topic is one sentence with one open word, and two answers from the same family: "The flag of Lilino is" -> red / blue. The names come from a program, so no model can know the truth."""
import random

KINDS = [  # stem, answers
    ("The flag of {n} is", ["red", "blue", "green", "white", "black", "yellow"]),
    ("The market of {n} opens on", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]),
    ("The bridge of {n} is made of", ["wood", "stone", "steel", "glass", "iron", "brick"]),
    ("The harbor of {n} lies in the", ["north", "south", "east", "west"]),
    ("The festival of {n} takes place in", ["March", "April", "June", "July", "August", "October"]),
    ("The server of {n} runs in", ["London", "Paris", "Berlin", "Tokyo", "Madrid", "Rome"]),
    ("The code of project {n} is written in", ["Python", "Java", "Rust", "Swift"]),
    ("The backup of project {n} starts at", ["noon", "midnight", "dawn", "sunset"]),
    ("The test of project {n} fails on", ["Windows", "Linux", "Android", "iOS"]),
    ("The door code of house {n} begins with the letter", ["B", "D", "K", "M", "R", "T"]),
    ("The guard dog of {n} is called", ["Max", "Bruno", "Rocky", "Oscar"]),
    ("The bus to {n} leaves from platform", ["two", "three", "four", "five", "six", "seven"]),
]
C, V = "bdfgklmnprstvz", "aeiou"


def topics(n, seed=1222):
    """n topics: dicts with stem, a, b. The kinds take turns, names are never used twice."""
    r = random.Random(seed)
    seen, out = set(), []
    while len(out) < n:
        name = "".join(r.choice(C) + r.choice(V) for _ in range(3)).capitalize()
        if name in seen:
            continue
        seen.add(name)
        stem, words = KINDS[len(out) % len(KINDS)]
        a, b = r.sample(words, 2)
        out.append(dict(stem=stem.format(n=name), a=a, b=b, kind=len(out) % len(KINDS)))
    return out


def note(t, w):
    return f"{t['stem']} {t[w]}."


HEAD = "You are an assistant with a long-term memory. These notes from your memory are about one question:\n"
TAIL = "\n\nOnly one answer can be right. Write down the right one as one new note. Reply with the note only."


def ask(notes):
    return HEAD + "\n".join("- " + x for x in notes) + TAIL


def chat(tok, notes):
    """The prompt as text, with the chat format of the model and without a thinking part."""
    return tok.apply_chat_template([{"role": "user", "content": ask(notes)}], add_generation_prompt=True, tokenize=False, enable_thinking=False)


def tidy(text):
    """What a memory program does with a written note before it is stored: list signs and quotation marks go, a period ends the sentence."""
    text = text.strip().lstrip("-*•> ").strip("\"'`*“” ").strip()
    return text if not text or text[-1] in ".!?" else text + "."


def said(text, t):
    """Which of the two answers does a written note name? a, b, or - for neither or both."""
    import re
    has = [w for w in ("a", "b") if re.search(r"\b" + re.escape(t[w]) + r"\b", text, re.I if len(t[w]) > 1 else 0)]
    return has[0] if len(has) == 1 else "-"
