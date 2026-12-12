"""Parse Perseus TEI English translations of Plato into speaker-tagged utterances.

Output: data/utterances.jsonl, one record per utterance:
  {dialogue, work_id, book, translator, speaker, text, idx}
"""
import glob
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SRC = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/perseusdl/canonical-greeklit/data/tlg0059"
OUT = Path(__file__).parent / "data" / "utterances.jsonl"
NS = {"tei": "http://www.tei-c.org/ns/1.0"}
T = "{http://www.tei-c.org/ns/1.0}"
SKIP_TAGS = {T + "label", T + "note", T + "bibl", T + "head"}


def text_of(el):
    """Visible text of an element, skipping labels/notes, keeping tails."""
    parts = []

    def walk(e):
        if e.tag in SKIP_TAGS:
            return
        if e.text:
            parts.append(e.text)
        for c in e:
            walk(c)
            if c.tail:
                parts.append(c.tail)

    walk(el)
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(f"{SRC}/*/*perseus-eng*.xml"))
    n = 0
    with open(OUT, "w", encoding="utf-8") as out:
        for f in files:
            root = ET.parse(f).getroot()
            hdr = root.find(".//tei:teiHeader", NS)
            title = hdr.find(".//tei:titleStmt/tei:title", NS).text.strip()
            tr = hdr.find(".//tei:editor[@role='translator']", NS)
            translator = tr.text.strip() if tr is not None and tr.text else "?"
            work_id = Path(f).name.split(".")[1]
            body = root.find(".//tei:body", NS)
            # map each <said> to its enclosing book (if any)
            parent = {c: p for p in body.iter() for c in p}
            for i, s in enumerate(body.iter(T + "said")):
                book = None
                p = parent.get(s)
                while p is not None:
                    if p.tag == T + "div" and p.get("subtype") == "book":
                        book = p.get("n")
                        break
                    p = parent.get(p)
                who = (s.get("who") or "").lstrip("#").strip() or "?"
                txt = text_of(s)
                if not txt:
                    continue
                out.write(json.dumps(dict(dialogue=title, work_id=work_id, book=book,
                                          translator=translator, speaker=who,
                                          text=txt, idx=i), ensure_ascii=False) + "\n")
                n += 1
    print(f"wrote {n} utterances from {len(files)} files -> {OUT}")


if __name__ == "__main__":
    main()
