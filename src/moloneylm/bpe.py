lazy import json
import re
from typing import Iterable
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from dataclasses import dataclass, asdict
import random
from pathlib import Path
import os
from typing import Iterator
lazy from tqdm import tqdm

INPUT_DIR = Path("input")
os.makedirs(INPUT_DIR, exist_ok=True)
OUTPUT_DIR = Path("output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def _get_training_data(path: str | Path):
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()

TRAINING_DATA = [_get_training_data(Path(INPUT_DIR, "training_data.txt"))] # TODO: jank as shit remove later. placeholder file to replace with cli args

CHUNK_PATTERN = re.compile(r"\s?\w+|\s+|[^\w\s]+")

INVALID_BYTES = [ # bytes that shouldn't be used by tokenizer
    '\0', # would be bad if parsing cstrings
    '\x9d' # annoying when accidentally printed by terminal
]

NO_PAIR = sentinel("NO_PAIR")

@dataclass
class Pair:
    # pair with frequency to allow for frequency-based generation
    l: str
    r: str
    freq: int

    def __iter__(self):
        yield self.l
        yield self.r
        yield self.freq


type BytePairs = dict[str, Pair]
type PairCount = dict[tuple[str,str], int]

class Tokenizer:
    def __init__(self, pairs: BytePairs = {}, used_bytes: set[int] = set()):
        self.pairs = pairs.copy()
        self.used_bytes = used_bytes.copy()

    @staticmethod
    def construct_from_data(data: Iterable[str] = TRAINING_DATA, iterations: int = 100, n_jobs: int = 1, chunk_size: int = 10000):
        tok = Tokenizer()
        return tok.fit(data, iterations=iterations, n_jobs=n_jobs, chunk_size=chunk_size)
    
    pairs: BytePairs
    used_bytes: set[int] # in ord for chars

    def _update_used_bytes(self, text: str):
        self.used_bytes.update([ord(t) for t in text])

    @staticmethod
    def _get_pair_counts(text: str) -> PairCount:
        counts: PairCount = {}
        for i in range(1, len(text)):
            byte_pair = (text[i-1], text[i])
            if byte_pair not in counts.keys():
                counts[byte_pair] = 0
            counts[byte_pair] += 1
        return counts

    @staticmethod
    def _parse_chunk_groups(chunk_group: list[str]):
        chunk_counts: list[PairCount] = []
        for chunk in chunk_group:
            result = Tokenizer._get_pair_counts(chunk)
            chunk_count = result
            chunk_counts.append(chunk_count)
        return chunk_counts

    @staticmethod
    def _get_frequent_pair_chunked(text: str, *, chunk_size: int = 10000, n_jobs: int = 1) -> Pair | NO_PAIR:
        chunk_counts: list[PairCount] = []
        counts: PairCount = {}
        
        chunks: list[str] = CHUNK_PATTERN.findall(text)
        chunk_groups = [chunks[i:i + chunk_size] for i in range(0, len(chunks), chunk_size)]
        with ProcessPoolExecutor(max_workers=n_jobs) as exe:
            group_counts: Iterator[list[PairCount]] = exe.map(Tokenizer._parse_chunk_groups, chunk_groups)

        for group_count in group_counts:
            for count in group_count:
                chunk_counts.append(count)
        for chunk_count in chunk_counts:
            for key in chunk_count.keys():
                if key not in counts.keys():
                    counts[key] = 0
                counts[key] += chunk_count[key]

        highest = NO_PAIR
        for key in counts.keys():
            if highest is NO_PAIR:
                highest = key, counts[key]
                continue
            if counts[key] > highest[1]:
                highest = key, counts[key]
        if highest is NO_PAIR:
            return highest
        return Pair(*highest[0], highest[1])

    def _get_unused_byte(self, *, offset: int = ord('a')) -> int:
        i = offset
        while True:
            if (i not in self.used_bytes) and (chr(i) not in INVALID_BYTES):
                return i
            i += 1

    def encode(self, text: str, *, n_jobs: int = 1):
        while True:
            most_frequent = self._get_frequent_pair_chunked(text, n_jobs=n_jobs)
            if most_frequent is NO_PAIR:
                break
            found: bool = False
            for alias in self.pairs.keys():
                pair = self.pairs[alias]
                if (most_frequent.l == pair.l) and (most_frequent.r == pair.r):
                    found = True
                    text = text.replace((most_frequent.l + most_frequent.r), alias)
            if not found: # no more text to encode
                break
        
        return text

    
     
    def fit(self, data: Iterable[str], *, iterations: int = 10, n_jobs: int = 1, chunk_size=10000) -> Tokenizer:
        # encodes multiple pieces of data in place. Separated by newlines which may cause weird side effects. 
        # TODO: Look into a more effective method of passing data in (similar to sklearn?)
        text = "".join([txt + '\n' for txt in data])
        for i in tqdm(range(iterations)):
            self._update_used_bytes(text)
            most_frequent = self._get_frequent_pair_chunked(text, chunk_size=chunk_size, n_jobs=n_jobs)
            if most_frequent is NO_PAIR:
                return self
            alias = chr(self._get_unused_byte())
            self.pairs[alias] = most_frequent
            text = text.replace((most_frequent.l + most_frequent.r), alias)
        return self

    def decode(self, text: str, *, limit: int  = 0):
        limited: bool = False
        if limit > 0:
            limited = True
        while True:
            found: bool = False
            for alias in self.pairs.keys():
                if alias in text:
                    found = True
                    pair = self.pairs[alias]
                    text = text.replace(alias, (pair.l + pair.r))
            if not found:
                break
            if limited: # limits the decode
                if limit > 0:
                    limit -= 1
                else:
                    break
        return text
    
    def save_pairs(self, out_path: str | Path):
        with open(out_path, 'w') as f:
            pairs = {token: asdict(self.pairs[token]) for token in self.pairs}
            f.write(json.dumps(pairs, indent=1))

    # getter with identity return for processes
    def _get_decodeded_token(self, token: str):
        return token, self.decode(token)
    
    def get_grammar(self, *, n_jobs: int = 1):
        tokens = {}

        with ProcessPoolExecutor(max_workers=n_jobs) as exe:
            results = list(exe.map(self._get_decodeded_token, self.pairs.keys()))

            for token, expanded in results:
                tokens[token] = expanded
        return tokens

    # more human readable representation of tokens, cannot be parsed by tokenizer (yet?)
    def save_grammar(self, out_path: str | Path, /, n_jobs: int = 1):
        with open(out_path, 'w') as f:
            grammar = self.get_grammar(n_jobs=n_jobs)
            f.write(json.dumps(grammar, indent=1))

    def load_pairs(self, in_path: str | Path):
        # TODO: Fix bug where data cannot be loaded correctly
        with open(in_path, 'r') as f:
            self.pairs = json.loads(f.read())


class Predictor:
    def __init__(self, tokenizer: Tokenizer):
        self.tok = tokenizer
    tok: Tokenizer

    def predict(self, token: str, max_length: int = 256):
        text = ""
        freq_total = sum([pair.freq for pair in self.tok.pairs.values()])
        for i in range(max_length):
            while True:
                next: list[Pair] = []
                for key in self.tok.pairs.keys():
                    current = self.tok.pairs[key]
                    l, r, freq = current.l, current.r, current.freq
                    if l == token:
                        next.append(current)
                if len(next) > 0: break
                if token not in self.tok.pairs.keys(): break
                token = self.tok.pairs[token].r
                #print(token)
            if len(next) == 0: break # no tokens left to generate
            choices = random.choices(next, [pair.freq/freq_total for pair in next])
            next_token = choices[0].r
            text += next_token
            token = next_token
        return text

def run_predict(tok: Tokenizer, start_text: str):
    encoded = tok.encode(start_text, n_jobs=16)
    start_token = encoded[-1]
    pred = Predictor(tok)
    predicted = pred.predict(start_token)
    decoded_pred = pred.tok.decode(predicted)
    return start_text + decoded_pred