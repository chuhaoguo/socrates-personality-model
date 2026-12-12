"""Ask the model about any English passage.

    python predict.py "Tell me, what is justice? For I do not know."
"""
import re
import sys

from common import HERE, load_tokenizer
from evaluate import load_model, predict


def main():
    text = " ".join(sys.argv[1:]) or "Tell me then, what is justice? For I confess I do not know."
    text = re.sub(r"\bSocrates\b", "NAME", text)   # the model was trained with names masked
    model, tok = load_model(HERE / "checkpoints" / "best.pt"), load_tokenizer()
    s = predict(model, tok, [text], "S")[0]
    p = predict(model, tok, [text], "P")[0]
    print(f"Spoken by Socrates?   {s:.2f}")
    print(f"Persona:              {'B (middle)' if p > .5 else 'A (early)'}  (P(B) = {p:.2f})")


if __name__ == "__main__":
    main()
