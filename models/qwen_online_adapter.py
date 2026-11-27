"""Answer-only LoRA updates for a frozen local Qwen3 model."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import time

from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load, save
import torch
from torch.nn import functional as F

from runtime.online_learning import question_messages


@dataclass(frozen=True)
class OnlineLoraConfig:
    layers: int = 4
    rank: int = 8
    alpha: int = 16
    epochs: int = 4
    learning_rate: float = 0.001
    max_training_tokens: int = 256
    seed: int = 7

    def __post_init__(self):
        for name in ("layers", "rank", "alpha", "epochs", "max_training_tokens"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be a nonnegative signed 64-bit integer")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning rate must be positive and finite")


class QwenOnlineAdapter:
    """Own one PEFT adapter and its inference model for a single learning session."""

    def __init__(self, local_model, config=OnlineLoraConfig()):
        model = local_model.model
        if config.layers > model.config.num_hidden_layers:
            raise ValueError("LoRA layer count exceeds the model's layer count")
        self.local_model = local_model
        self.config = config
        self.device = model.device
        first_layer = model.config.num_hidden_layers - config.layers
        layers = list(range(first_layer, model.config.num_hidden_layers))
        devices = [self.device.index] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(config.seed)
            if devices:
                torch.cuda.default_generators[self.device.index].manual_seed(config.seed)
            self.model = get_peft_model(
                model,
                LoraConfig(
                    task_type="CAUSAL_LM",
                    r=config.rank,
                    lora_alpha=config.alpha,
                    target_modules=["q_proj", "v_proj", "down_proj"],
                    layers_to_transform=layers,
                    layers_pattern="layers",
                ),
            ).eval()
        self.local_model.model = self.model
        self.trainable = tuple(parameter for parameter in self.model.parameters() if parameter.requires_grad)
        self.initial_weights = self.checkpoint()
        self.fingerprint = hashlib.sha256(
            json.dumps({
                "config": asdict(config),
                "model": self.local_model.file_hashes,
                "dtype": str(self.local_model.dtype),
                "initial_adapter": hashlib.sha256(self.initial_weights).hexdigest(),
            }, sort_keys=True).encode()
        ).hexdigest()

    def checkpoint(self):
        state = get_peft_model_state_dict(self.model, save_embedding_layers=False)
        return save({key: state[key].detach().cpu().contiguous() for key in sorted(state)})

    def restore(self, checkpoint):
        state = load(checkpoint)
        expected = get_peft_model_state_dict(self.model, save_embedding_layers=False)
        if state.keys() != expected.keys() or any(
            state[key].shape != expected[key].shape or state[key].dtype != expected[key].dtype
            for key in state
        ):
            raise ValueError("checkpoint does not match this adapter")
        set_peft_model_state_dict(self.model, state)

    def generate(self, messages, *, max_new_tokens):
        return self.local_model.generate(messages, max_new_tokens=max_new_tokens)

    def generate_stream(self, messages, *, max_new_tokens, on_text, stop_event, question=None,
                        answer_prefix=""):
        return self.local_model.generate_stream(
            messages, max_new_tokens=max_new_tokens, on_text=on_text, stop_event=stop_event,
            answer_prefix=answer_prefix,
        )

    def generate_frozen_stream(self, messages, *, max_new_tokens, on_text, stop_event, answer_prefix=""):
        with self.model.disable_adapter():
            return self.generate_stream(
                messages, max_new_tokens=max_new_tokens, on_text=on_text, stop_event=stop_event,
                answer_prefix=answer_prefix,
            )

    def generate_frozen(self, messages, *, max_new_tokens):
        with self.model.disable_adapter():
            return self.generate(messages, max_new_tokens=max_new_tokens)

    @torch.inference_mode()
    def score_frozen_labels(self, conversations, labels):
        """Return first-token logits for the specified labels with LoRA disabled."""
        if not conversations:
            return [], {"model_calls": 0, "input_tokens": 0, "output_tokens": 0}
        if any(not isinstance(row, (tuple, list)) or not row for row in conversations):
            raise ValueError("each score input must be a nonempty message sequence")
        tokenizer = self.local_model.tokenizer
        label_ids = [tokenizer.encode(label, add_special_tokens=False) for label in labels]
        if not labels or any(len(ids) != 1 for ids in label_ids):
            raise ValueError("each comparison label must be a single token")
        ids = [row[0] for row in label_ids]
        prompts = [self.local_model.render_prompt(messages) for messages in conversations]
        scores = []
        input_tokens = model_calls = 0
        with self.model.disable_adapter():
            for start in range(0, len(prompts), 8):
                texts = prompts[start:start + 8]
                batch = tokenizer(
                    texts, return_tensors="pt", padding=True, padding_side="left",
                    add_special_tokens=False,
                ).to(self.device)
                if (batch["input_ids"].shape[1] > self.local_model.limit
                        or any(len(text) + 8 > self.local_model.limit for text in texts)):
                    raise ValueError("routing input exceeds context budget")
                output = self.model(
                    input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                    logits_to_keep=1, use_cache=False,
                )
                scores.extend(output.logits[:, -1, ids].float().tolist())
                input_tokens += batch["attention_mask"].sum().item()
        return scores, {
            "model_calls": (len(prompts) + 7) // 8,
            "input_tokens": input_tokens,
            "output_tokens": 0,
        }

    def _training_row(self, question, answer):
        tokenizer = self.local_model.tokenizer
        prompt = self.local_model.render_prompt(question_messages(question))
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        completion = tokenizer.encode(answer, add_special_tokens=False)
        if not prefix or not completion or any(token in tokenizer.all_special_ids for token in completion):
            raise ValueError("training answer must contain ordinary text tokens")
        tokens = prefix + completion + [tokenizer.eos_token_id]
        if len(tokens) > self.config.max_training_tokens:
            raise ValueError("training example exceeds the prompt and completion token budget")
        inputs = torch.tensor([tokens[:-1]], device=self.device)
        targets = torch.tensor(tokens[len(prefix):], device=self.device)
        return inputs, targets

    @torch.enable_grad()
    def fit(self, examples):
        """Rebuild from the seeded initial weights using only currently active feedback."""
        started = time.perf_counter()
        rows = [self._training_row(item.question, item.answer) for item in examples]
        self.restore(self.initial_weights)
        self.model.zero_grad(set_to_none=True)
        losses = []
        if rows:
            optimizer = torch.optim.AdamW(
                self.trainable, lr=self.config.learning_rate, weight_decay=0.0, foreach=False,
            )
            try:
                for epoch in range(self.config.epochs):
                    order = rows[epoch % len(rows):] + rows[:epoch % len(rows)]
                    epoch_loss = 0.0
                    for ids, targets in order:
                        optimizer.zero_grad(set_to_none=True)
                        output = self.model(input_ids=ids, logits_to_keep=targets.numel(), use_cache=False)
                        loss = F.cross_entropy(output.logits[0].float(), targets)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.trainable, 1.0, error_if_nonfinite=True)
                        optimizer.step()
                        epoch_loss += loss.detach().item()
                    losses.append(epoch_loss / len(rows))
            finally:
                self.model.zero_grad(set_to_none=True)
        return {
            "steps": len(rows) * self.config.epochs,
            "training_input_tokens": self.config.epochs * sum(ids.numel() for ids, _ in rows),
            "training_target_tokens": self.config.epochs * sum(targets.numel() for _, targets in rows),
            "mean_loss_by_epoch": losses,
            "trainable_parameters": sum(parameter.numel() for parameter in self.trainable),
            "service_seconds": time.perf_counter() - started,
        }
