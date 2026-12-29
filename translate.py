"""Перевод сохранённой моделью в новом процессе, без обучения.

    python translate.py "I have a dog." "Tom can't swim."
    python translate.py --model bpe100 "I have a dog."
    python translate.py < phrases.txt          # по одной фразе на строку

Токенизатор и сеть повторяют notebooks/HW4_A.ipynb (основа — семинар 4).
"""

import argparse
import math
import re
import sys
import unicodedata
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
PAD, BOS, EOS, UNK = range(4)
SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>"]
END = "</w>"
NORMALIZATION = "nfkc-casefold-apostrophe-v1"


def words(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return re.findall(r"\w+(?:['-]\w+)*|[^\w\s]", text)


def merge(symbols, pair):
    result, i = [], 0
    while i < len(symbols):
        if symbols[i:i + 2] == pair:
            result.append("".join(pair))
            i += 2
        else:
            result.append(symbols[i])
            i += 1
    return tuple(result)


class BPE:
    def __init__(self, alphabet, rules):
        self.ranks = {tuple(p): i for i, p in enumerate(rules)}
        pieces = SPECIAL + list(alphabet) + [END] + ["".join(p) for p in rules]
        self.tokens = list(dict.fromkeys(pieces))
        self.ids = {p: i for i, p in enumerate(self.tokens)}

    def split_word(self, word):
        seq = tuple(word) + (END,)
        while len(seq) > 1:
            pair = min((p for p in zip(seq, seq[1:]) if p in self.ranks), key=self.ranks.get, default=None)
            if pair is None:
                break
            seq = merge(seq, pair)
        return seq

    def encode(self, text):
        return [self.ids.get(p, UNK) for w in words(text) for p in self.split_word(w)]

    def decode(self, ids):
        chunks = []
        for i in ids:
            if i == EOS:
                break
            if i not in (PAD, BOS):
                chunks.append("�" if i == UNK else self.tokens[i])
        text = " ".join("".join(chunks).replace(END, " ").split())
        return re.sub(r"\s+([.,!?;:])", r"\1", text)


class Encoder(nn.Module):
    def __init__(self, vocab, dim, hidden):
        super().__init__()
        self.lookup = nn.Embedding(vocab, dim, padding_idx=PAD)
        self.gru = nn.GRU(dim, hidden, batch_first=True, bidirectional=True)

    def forward(self, x):
        mask = x.ne(PAD)
        seq = pack_padded_sequence(self.lookup(x), mask.sum(1), batch_first=True, enforce_sorted=False)
        packed, last = self.gru(seq)
        memory, _ = pad_packed_sequence(packed, batch_first=True, total_length=x.size(1))
        return memory, torch.cat([last[0], last[1]], dim=-1).unsqueeze(0), mask


class Translator(nn.Module):
    def __init__(self, src_size, tgt_size, dim, hidden, dropout):
        super().__init__()
        width = 2 * hidden
        self.encoder = Encoder(src_size, dim, hidden)
        self.lookup = nn.Embedding(tgt_size, dim, padding_idx=PAD)
        self.decoder = nn.GRU(dim, width, batch_first=True)
        self.query = nn.Linear(width, width, bias=False)
        self.fuse = nn.Sequential(nn.Linear(2 * width, width), nn.Tanh(), nn.Dropout(dropout))
        self.head = nn.Linear(width, tgt_size)

    def decode(self, prefix, state, memory, mask):
        states, state = self.decoder(self.lookup(prefix), state)
        scores = self.query(states) @ memory.transpose(1, 2) / math.sqrt(memory.size(-1))
        attention = scores.masked_fill(~mask[:, None, :], -torch.inf).softmax(dim=-1)
        features = torch.cat([states, attention @ memory], dim=-1)
        return self.head(self.fuse(features)), state, attention


def load(name):
    saved = torch.load(ARTIFACTS / f"{name}.pt", map_location="cpu", weights_only=True)
    assert saved["special"] == SPECIAL and saved["end"] == END and saved["normalization"] == NORMALIZATION
    source, target = BPE(**saved["source"]), BPE(**saved["target"])
    model = Translator(**saved["config"])
    model.load_state_dict(saved["weights"])
    return model.eval(), source, target


@torch.inference_mode()
def translate(model, source, target, texts, max_steps=28):
    sentences = []
    for start in range(0, len(texts), 100):
        x = pad_sequence([torch.tensor(source.encode(s) + [EOS]) for s in texts[start:start + 100]],
                         batch_first=True, padding_value=PAD)
        memory, state, mask = model.encoder(x)
        finished = torch.zeros(len(x), dtype=torch.bool)
        token = x.new_full((len(x), 1), BOS)
        ids = []
        for _ in range(max_steps):
            logits, state, _ = model.decode(token, state, memory, mask)
            logits[:, :, [PAD, BOS]] = -torch.inf
            choice = logits[:, 0].argmax(dim=-1).masked_fill(finished, PAD)
            ids.append(choice)
            finished |= choice.eq(EOS)
            if finished.all():
                break
            token = choice[:, None]
        sentences += [target.decode(row) for row in torch.stack(ids, 1).tolist()]
    return sentences


def main():
    for stream in (sys.stdin, sys.stdout):
        stream.reconfigure(encoding="utf-8")
    default = (ARTIFACTS / "chosen.txt").read_text(encoding="utf-8").strip()
    parser = argparse.ArgumentParser(description="Перевод EN → RU сохранённой моделью")
    parser.add_argument("phrases", nargs="*")
    parser.add_argument("--model", choices=["bpe100", "bpe400"], default=default)
    args = parser.parse_args()
    phrases = args.phrases or sys.stdin.read().splitlines()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print(*translate(*load(args.model), phrases), sep="\n")


if __name__ == "__main__":
    main()
