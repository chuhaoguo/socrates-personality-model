"""Build the two labeled tasks from the parsed Plato corpus.

Task S (speaker):  is this utterance spoken by Socrates?            label 1/0
Task P (persona):  is this Socratic passage from Persona A or B?    A=0, B=1

Design decisions (see README for the reasoning):
- Task S uses only *dramatic* dialogues (every line tagged with its speaker).
  Narrated dialogues (Republic, Phaedo, Symposium, Parmenides, Charmides, Lysis,
  Protagoras, Euthydemus) put other people's words inside the narrator's lines.
- Utterances shorter than 8 words are dropped ("Certainly, Socrates." is trivial).
- All personal names are replaced by NAME, so the model cannot cheat on vocatives.
- Task P uses only the Fowler and Shorey translations, both of which cover
  Persona A *and* Persona B dialogues, so translator style cannot predict the label.
  Lamb (who translated only Persona-A dialogues) is excluded from Task P.
- Persona A = early dialogues: Apology, Crito, Euthyphro, Hippias Major,
  Hippias Minor, Republic Book I.
  Persona B = middle dialogues: Republic Books II-X, Phaedrus, Cratylus,
  Theaetetus, Philebus.
- Split by position inside each work: first 80% train, next 10% val, last 10% test.
"""
import json
import random
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
SRC = Path(sys.argv[1] if len(sys.argv) > 1 else
           "/home/claude/perseusdl/canonical-greeklit/data/tlg0059")
OUT = HERE / "data"
T = "{http://www.tei-c.org/ns/1.0}"
SKIP = {T + "label", T + "note", T + "bibl", T + "head"}

DRAMATIC = ["Euthyphro", "Crito", "Cratylus", "Theaetetus", "Philebus", "Phaedrus",
            "Alcibiades 1", "Alcibiades 2", "Hipparchus", "Theages", "Laches",
            "Gorgias", "Meno", "Hippias Major", "Hippias Minor", "Ion", "Menexenus",
            "Minos"]
PERSONA_A = ["Euthyphro", "Crito", "Hippias Major", "Hippias Minor"]  # + Apology, Republic 1
PERSONA_B = ["Phaedrus", "Cratylus", "Theaetetus", "Philebus"]       # + Republic 2-10
MIN_WORDS = 8
CHUNK_WORDS = 64
EXTRA_NAMES = ["Socrates", "Meletus", "Anytus", "Lycon", "Sophroniscus", "Chaerephon",
               "Thrasymachus", "Glaucon", "Adeimantus", "Polemarchus", "Cephalus",
               "Cleitophon", "Niceratus", "Lysias", "Charmantides", "Xanthippe",
               "Simmias", "Cebes", "Diotima", "Prodicus", "Hippias", "Gorgias",
               "Protagoras", "Euthydemus", "Dionysodorus"]


def text_of(el):
    parts = []

    def walk(e):
        if e.tag in SKIP:
            return
        if e.text:
            parts.append(e.text)
        for c in e:
            walk(c)
            if c.tail:
                parts.append(c.tail)
    walk(el)
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def split_of(frac):
    return "train" if frac < 0.8 else ("val" if frac < 0.9 else "test")


def chunk_words(text, n=CHUNK_WORDS):
    w = text.split()
    out = [" ".join(w[i:i + n]) for i in range(0, len(w), n)]
    if len(out) > 1 and len(out[-1].split()) < n // 2:   # merge a short tail
        out[-2] = out[-2] + " " + out.pop()
    return out


def main():
    utts = [json.loads(l) for l in open(OUT / "utterances.jsonl", encoding="utf-8")]

    # ---- name masking --------------------------------------------------------
    names = set(EXTRA_NAMES)
    for u in utts:
        for part in u["speaker"].split("#"):
            part = part.strip()
            if part and part[0].isupper() and part.isascii() and " " not in part:
                names.add(part)
    names -= {"Athenian", "Stranger", "Friend", "Companion"}
    name_re = re.compile(r"\b(" + "|".join(sorted(map(re.escape, names), key=len,
                                                   reverse=True)) + r")(?:’s|'s)?\b")

    def mask(t):
        return name_re.sub("NAME", t)

    # ---- Task S --------------------------------------------------------------
    S = []
    by_dlg = defaultdict(list)
    for u in utts:
        if u["dialogue"] in DRAMATIC:
            by_dlg[u["dialogue"]].append(u)
    for dlg, us in by_dlg.items():
        us.sort(key=lambda u: u["idx"])
        for i, u in enumerate(us):
            if len(u["text"].split()) < MIN_WORDS:
                continue
            S.append(dict(task="S", text=mask(u["text"]),
                          label=int(u["speaker"] == "Socrates"),
                          source=dlg, translator=u["translator"],
                          split=split_of(i / len(us))))

    # ---- Task P --------------------------------------------------------------
    P = []

    def add_chunks(text, source, persona, translator):
        cs = chunk_words(mask(text))
        for i, c in enumerate(cs):
            P.append(dict(task="P", text=c, label=persona, source=source,
                          translator=translator, split=split_of(i / len(cs))))

    for dlg in PERSONA_A + PERSONA_B:
        us = sorted((u for u in utts if u["dialogue"] == dlg and u["speaker"] == "Socrates"),
                    key=lambda u: u["idx"])
        add_chunks(" ".join(u["text"] for u in us), dlg,
                   0 if dlg in PERSONA_A else 1, us[0]["translator"])

    # Apology: a monologue by Socrates, not tagged with <said>; use the whole body.
    apo = ET.parse(next(SRC.glob("tlg002/*perseus-eng*.xml"))).getroot()
    add_chunks(text_of(apo.find(f".//{T}body")), "Apology", 0, "Harold North Fowler")

    # Republic: narrated by Socrates throughout; Book 1 = Persona A, Books 2-10 = B.
    rep = ET.parse(next(SRC.glob("tlg030/*perseus-eng*.xml"))).getroot()
    for div in rep.iter(T + "div"):
        if div.get("subtype") == "book":
            n = int(div.get("n"))
            add_chunks(text_of(div), f"Republic {n}", 0 if n == 1 else 1, "Paul Shorey")

    # ---- write + report ------------------------------------------------------
    rows = S + P
    random.Random(0).shuffle(rows)
    with open(OUT / "dataset.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    for task in "SP":
        c = Counter((r["split"], r["label"]) for r in rows if r["task"] == task)
        print(task, dict(sorted(c.items())))
    c = Counter((r["translator"].split()[-1], r["label"]) for r in P)
    print("P by translator/label", dict(sorted(c.items())))
    print("names masked:", len(names))


if __name__ == "__main__":
    main()
