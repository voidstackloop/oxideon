"""Byte-Pair Encoding (BPE) subword tokenizer for NLP and LLMs.

Implements:
  - BPETokenizer: Trainable byte-pair subword encoder with frequency-aggregated merge training,
    special tokens, batch encoding/decoding, and deterministic serialization.
"""

from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Optional, Set, Sequence
import json
import os
import tempfile


def _train_merges_py(
    word_counts: Dict[str, int], vocab: Sequence[str], max_vocab_size: int, min_freq: int
) -> List[Tuple[str, str]]:
    """Reference merge-learning loop; the native ``_bpe_train_word_merges`` follows the same rules (highest count,
    ties to the first-seen pair, results already in the vocabulary add no entry) and is used when available."""
    in_vocab = set(vocab)
    splits = {w: list(w) for w in word_counts}
    merges: List[Tuple[str, str]] = []
    while len(in_vocab) < max_vocab_size:
        pair_counts: Dict[Tuple[str, str], int] = defaultdict(int)
        for w, count in word_counts.items():
            syms = splits[w]
            for i in range(len(syms) - 1):
                pair_counts[(syms[i], syms[i + 1])] += count
        best_pair = None
        best_freq = min_freq - 1
        for pair, freq in pair_counts.items():
            if freq > best_freq:
                best_pair, best_freq = pair, freq
        if best_pair is None:
            break
        merges.append(best_pair)
        p0, p1 = best_pair
        new_subword = p0 + p1
        in_vocab.add(new_subword)
        for w in word_counts:
            syms = splits[w]
            if len(syms) < 2:
                continue
            new_syms = []
            i, n = 0, len(syms)
            while i < n:
                if i < n - 1 and syms[i] == p0 and syms[i + 1] == p1:
                    new_syms.append(new_subword)
                    i += 2
                else:
                    new_syms.append(syms[i])
                    i += 1
            splits[w] = new_syms
    return merges


class BPETokenizer:
    """Byte-Pair Encoding (BPE) subword tokenizer."""

    def __init__(self):
        self.special_tokens = ["<pad>", "<unk>", "<bos>", "<eos>"]
        self.vocab: Dict[str, int] = {tok: i for i, tok in enumerate(self.special_tokens)}
        self.inv_vocab: Dict[int, str] = {i: tok for i, tok in enumerate(self.special_tokens)}
        self.merges: List[Tuple[str, str]] = []

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def pad_token_id(self) -> int:
        return self.vocab["<pad>"]

    @property
    def unk_token_id(self) -> int:
        return self.vocab["<unk>"]

    @property
    def bos_token_id(self) -> int:
        return self.vocab["<bos>"]

    @property
    def eos_token_id(self) -> int:
        return self.vocab["<eos>"]

    def train(self, corpus: List[str], max_vocab_size: int = 500, min_freq: int = 1):
        """Trains BPE merge rules over word frequencies (merge learning runs in Rust when the extension has it)."""
        if int(max_vocab_size) < 1:
            raise ValueError(f"max_vocab_size must be >= 1, got {max_vocab_size}")
        if int(min_freq) < 1:
            raise ValueError(f"min_freq must be >= 1, got {min_freq}")
        if isinstance(corpus, str):
            raise TypeError("corpus must be a list of strings, not a single string")
        # 1. Initialize character vocabulary (always include space so word boundaries survive)
        char_set: Set[str] = {" "}
        for text in corpus:
            char_set.update(list(text))

        for char in sorted(char_set):
            if char not in self.vocab:
                idx = len(self.vocab)
                self.vocab[char] = idx
                self.inv_vocab[idx] = char

        # 2. Count word frequencies across corpus once, then learn merges (Rust when the extension has it)
        word_counts = Counter(word for doc in corpus for word in doc.split())
        try:
            from .oxideon import _bpe_train_word_merges as _native_merges
        except ImportError:
            _native_merges = None
        if _native_merges is not None:
            learned = _native_merges([(list(w), int(c)) for w, c in word_counts.items()], list(self.vocab),
                                     int(max_vocab_size), int(min_freq))
        else:
            learned = _train_merges_py(dict(word_counts), list(self.vocab), int(max_vocab_size), int(min_freq))
        for p0, p1 in learned:
            self.merges.append((p0, p1))
            new_subword = p0 + p1
            if new_subword not in self.vocab:
                idx = len(self.vocab)
                self.vocab[new_subword] = idx
                self.inv_vocab[idx] = new_subword

    def _apply_merges(self, symbols: List[str], rank: Optional[Dict[Tuple[str, str], int]] = None) -> List[str]:
        """Greedily merges the lowest-rank pair first (Sennrich et al. reference BPE)."""
        if rank is None:
            rank = {pair: i for i, pair in enumerate(self.merges)}
        symbols = list(symbols)
        get = rank.get
        while len(symbols) >= 2:
            best_rank = None
            best_idx = -1
            for i in range(len(symbols) - 1):
                r = get((symbols[i], symbols[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_idx = i
            if best_idx < 0:
                break
            symbols[best_idx : best_idx + 2] = [symbols[best_idx] + symbols[best_idx + 1]]
        return symbols

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        """Encodes text into a sequence of token IDs."""
        tokens: List[int] = []
        if add_special_tokens:
            tokens.append(self.bos_token_id)

        rank, cache = self._encode_state()
        unk = self.unk_token_id
        space_id = self.vocab.get(" ")
        words = text.split(" ")
        last_idx = len(words) - 1
        for w_idx, word in enumerate(words):
            ids = cache.get(word)
            if ids is None:
                # per-word cache: the merge loop is O(len(word)^2) in Python and natural text repeats words a lot
                ids = [self.vocab.get(sw, unk) for sw in self._apply_merges(list(word), rank)]
                if len(cache) < 100_000:
                    cache[word] = ids
            tokens.extend(ids)
            if w_idx < last_idx and space_id is not None:
                tokens.append(space_id)

        if add_special_tokens:
            tokens.append(self.eos_token_id)

        return tokens

    def _encode_state(self):
        """Merge ranks and the word -> ids cache, rebuilt whenever the merges or the vocabulary change."""
        key = (len(self.merges), self.merges[-1] if self.merges else None, len(self.vocab), id(self.vocab))
        if getattr(self, "_enc_key", None) != key:
            self._enc_rank = {pair: i for i, pair in enumerate(self.merges)}
            self._enc_cache = {}
            self._enc_key = key
        return self._enc_rank, self._enc_cache

    def encode_batch(self, texts: Sequence[str], add_special_tokens: bool = False) -> List[List[int]]:
        """Encodes a batch of strings into lists of token IDs."""
        return [self.encode(t, add_special_tokens=add_special_tokens) for t in texts]

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """Decodes token IDs back into string."""
        pieces = []
        for tid in token_ids:
            tok = self.inv_vocab.get(tid, "<unk>")
            if skip_special_tokens and tok in self.special_tokens:
                continue
            pieces.append(tok)
        return "".join(pieces)

    def decode_batch(self, batch_token_ids: Sequence[List[int]], skip_special_tokens: bool = True) -> List[str]:
        """Decodes a batch of token ID sequences into strings."""
        return [self.decode(ids, skip_special_tokens=skip_special_tokens) for ids in batch_token_ids]

    def save(self, file_path: str):
        """Saves tokenizer state to JSON."""
        data = {
            "vocab": self.vocab,
            "merges": self.merges,
        }
        # atomic: a crash mid-write left a truncated JSON that load() could not read
        d = os.path.dirname(os.path.abspath(file_path))
        fd, tmp = tempfile.mkstemp(dir=d, prefix=".tok-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, file_path)
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise

    @classmethod
    def load(cls, file_path: str) -> "BPETokenizer":
        """Loads tokenizer state from JSON."""
        tokenizer = cls()
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        vocab = data.get("vocab") if isinstance(data, dict) else None
        merges = data.get("merges") if isinstance(data, dict) else None
        if not isinstance(vocab, dict) or not isinstance(merges, list):
            raise ValueError(f"{file_path}: expected an object with 'vocab' (dict) and 'merges' (list)")
        ids = list(vocab.values())
        if not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in ids) or len(set(ids)) != len(ids):
            raise ValueError(f"{file_path}: vocab ids must be distinct non-negative integers")
        missing = [t for t in tokenizer.special_tokens if t not in vocab]
        if missing:
            raise ValueError(f"{file_path}: vocab lacks special tokens {missing}")
        if not all(isinstance(m, list) and len(m) == 2 and all(isinstance(x, str) for x in m) for m in merges):
            raise ValueError(f"{file_path}: each merge must be a pair of strings")
        tokenizer.vocab = vocab
        tokenizer.inv_vocab = {int(v): k for k, v in vocab.items()}
        tokenizer.merges = [tuple(p) for p in merges]
        return tokenizer


__all__ = [
    "BPETokenizer",
]
