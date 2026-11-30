"""Continue a text prompt with a native PBSLM language checkpoint."""

import argparse
from pathlib import Path

import torch

from models.duplex_lm import DuplexLM, load_checkpoint
from runtime.duplex_tokens import DuplexTokenizer, END, SPECIAL, START


@torch.inference_mode()
def completion_tokens(model, ids, count, device):
    state = None
    for start in range(0, len(ids), model.config.window):
        chunk = torch.tensor([ids[start:start + model.config.window]], device=device)
        hidden, state = model.encode(chunk, state=state, keep_state=True)
    for index in range(count):
        logits = model.logits(hidden[:, -1]).float()
        end_score = logits[:, END].clone()
        logits[:, :len(SPECIAL)] = -torch.inf
        logits[:, END] = end_score
        token = int(logits.argmax(dim=-1).item())
        if token == END:
            break
        yield token
        if index + 1 < count:
            hidden, state = model.encode(logits.new_tensor([[token]], dtype=torch.long), state=state, keep_state=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/duplex_bpe8k.json"))
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("max tokens must be positive")

    torch.set_num_threads(2)
    model, checkpoint = load_checkpoint(args.checkpoint, args.tokenizer)
    del checkpoint
    if not isinstance(model, DuplexLM):
        parser.error("expected a native duplex language checkpoint")
    model.to(args.device).eval()
    tokenizer = DuplexTokenizer.load(args.tokenizer)
    ids = [START, *tokenizer.encode(args.prompt)]
    decoder = tokenizer.stream()
    for token in completion_tokens(model, ids, args.max_tokens, args.device):
        text = decoder.step(tokenizer.tokenizer, token)
        if text:
            print(text, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
