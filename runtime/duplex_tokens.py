"""Tokenizer and event vocabulary for the native PBSLM."""

from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel, DecodeStream
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel as BytePreTokenizer
from tokenizers.trainers import BpeTrainer


SPECIAL = (
    "<|pad|>", "<|start|>", "<|end|>", "<|input|>", "<|tick|>",
    "<|speak|>", "<|revise|>", "<|resume|>", "<|listen|>", "<|frame|>",
    "<|audio|>", "<|think|>", "<|interrupt|>", "<|english|>", "<|chinese|>",
)
PAD, START, END, INPUT, TICK, SPEAK, REVISE, RESUME, LISTEN, FRAME, AUDIO, THINK, INTERRUPT, ENGLISH, CHINESE = range(len(SPECIAL))


class DuplexTokenizer:
    def __init__(self, tokenizer):
        tokenizer.encode_special_tokens = True
        self.tokenizer = tokenizer
        if tuple(tokenizer.token_to_id(token) for token in SPECIAL) != tuple(range(len(SPECIAL))):
            raise ValueError("invalid PBSLM event vocabulary")
        self.vocab_size = tokenizer.get_vocab_size()

    @classmethod
    def load(cls, path):
        return cls(Tokenizer.from_file(str(Path(path))))

    @classmethod
    def train(cls, text, vocab_size):
        tokenizer = Tokenizer(BPE())
        tokenizer.pre_tokenizer = BytePreTokenizer(add_prefix_space=False)
        tokenizer.decoder = ByteLevel()
        tokenizer.train_from_iterator(text, BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            show_progress=False,
            initial_alphabet=BytePreTokenizer.alphabet(),
            special_tokens=list(SPECIAL),
        ))
        return cls(tokenizer)

    def save(self, path):
        self.tokenizer.save(str(path), pretty=False)

    def encode_batch(self, texts):
        return [item.ids for item in self.tokenizer.encode_batch(
            texts, add_special_tokens=False,
        )]

    def encode_with_offsets(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def encode(self, text):
        return self.encode_with_offsets(text).ids

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def stream(self):
        return DecodeStream(skip_special_tokens=True)
