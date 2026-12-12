"""Train a byte-level BPE tokenizer (vocab 8000) on the masked training texts only."""
import json
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

HERE = Path(__file__).parent


def main():
    rows = [json.loads(l) for l in open(HERE / "data" / "dataset.jsonl", encoding="utf-8")]
    texts = [r["text"] for r in rows if r["split"] == "train"]
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=8000, min_frequency=2,
                                  special_tokens=["[PAD]", "[CLS]"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts, trainer)
    tok.save(str(HERE / "tokenizer.json"))
    lens = [len(tok.encode(t).ids) for t in texts[:2000]]
    lens.sort()
    print("vocab", tok.get_vocab_size(), "median tokens", lens[len(lens) // 2],
          "p90", lens[int(len(lens) * .9)])


if __name__ == "__main__":
    main()
