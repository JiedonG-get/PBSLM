"""Load a fixed local Qwen3 checkpoint and generate direct answers."""
import hashlib
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList


class _StopOnInput(StoppingCriteria):
    def __init__(self, requested):
        self.requested = requested
        self.observed = False

    def __call__(self, input_ids, scores, **kwargs):
        self.observed = self.requested.is_set()
        return self.observed


class _VisibleTextStreamer(TextStreamer):
    def __init__(self, tokenizer, on_text, stop_event):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.on_text = on_text
        self.stop_event = stop_event
        self.first_fragment_at = None

    def on_finalized_text(self, text, stream_end=False):
        if text and not self.stop_event.is_set():
            if self.first_fragment_at is None:
                self.first_fragment_at = perf_counter()
            self.on_text(text)


class LocalQwenAdapter:
    def __init__(self, path, device='cuda', dtype='bfloat16'):
        self.path = Path(path).resolve(strict=True)
        if not self.path.is_dir():
            raise NotADirectoryError(self.path)
        self.device = device
        self.dtype = getattr(torch, dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.path, local_files_only=True, trust_remote_code=False,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.path, local_files_only=True, trust_remote_code=False,
            torch_dtype=self.dtype, low_cpu_mem_usage=True, attn_implementation='sdpa',
        ).to(device).eval()
        self.model.requires_grad_(False)
        if self.model.config.model_type != 'qwen3':
            raise ValueError('only local Qwen3 supported')
        if not self.tokenizer.chat_template:
            raise ValueError('checkpoint chat template required')
        self.limit = min(int(self.model.config.max_position_embeddings), 8192)
        self.eos_ids = self.model.generation_config.eos_token_id
        if isinstance(self.eos_ids, int):
            self.eos_ids = [self.eos_ids]
        if not self.eos_ids:
            raise ValueError('checkpoint EOS configuration required')
        self.think_start = self.tokenizer.convert_tokens_to_ids('<think>')
        self.think_end = self.tokenizer.convert_tokens_to_ids('</think>')
        self.file_hashes = self.checkpoint_hashes()

    def checkpoint_hashes(self):
        hashes = {}
        for path in sorted(self.path.iterdir()):
            if path.is_file():
                with path.open('rb') as stream:
                    hashes[path.name] = hashlib.file_digest(stream, 'sha256').hexdigest()
        return hashes

    def render_prompt(self, messages):
        if not isinstance(messages, (tuple, list)) or not messages:
            raise ValueError('nonempty chat messages required')
        for message in messages:
            if (not isinstance(message, dict)
                    or message.get('role') not in {'system', 'user', 'assistant'}
                    or not isinstance(message.get('content'), str)
                    or not message['content'].strip()):
                raise ValueError('chat messages require a role and nonempty content')
        if messages[-1]['role'] != 'user':
            raise ValueError('last chat message must have the user role')
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        if not prompt.endswith('<think>\n\n</think>\n\n'):
            raise ValueError('Qwen3 checkpoint template did not disable thinking')
        return prompt

    def _generation_inputs(self, messages, max_new_tokens, *, answer_prefix=""):
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 256:
            raise ValueError('generation token budget must be an integer in 1..256')
        prompt = self.render_prompt(messages)
        if answer_prefix:
            prefix_ids = self.tokenizer.encode(answer_prefix, add_special_tokens=False)
            if set(prefix_ids).intersection(self.tokenizer.all_special_ids):
                raise ValueError("assistant prefix must contain only visible text tokens")
            prompt += answer_prefix
        batch = self.tokenizer(prompt, return_tensors='pt', add_special_tokens=False).to(self.device)
        input_tokens = batch['input_ids'].shape[1]
        if input_tokens + max_new_tokens > self.limit:
            raise ValueError('context plus generation budget too long')
        return batch, input_tokens

    def _generate_tokens(self, batch, max_new_tokens, **options):
        output = self.model.generate(
            **batch, max_new_tokens=max_new_tokens, do_sample=False,
            temperature=None, top_k=None, top_p=None, eos_token_id=self.eos_ids,
            **options,
        )
        return output[0, batch['input_ids'].shape[1]:].tolist()

    def _generation_result(self, generated, input_tokens, max_new_tokens):
        answer_ids = generated
        thinking_detected = self.think_start in generated or self.think_end in generated
        if self.think_end in generated:
            last_think_end = len(generated) - 1 - generated[::-1].index(self.think_end)
            answer_ids = generated[last_think_end + 1:]
        thinking_incomplete = self.think_start in answer_ids
        text = '' if thinking_incomplete else self.tokenizer.decode(
            answer_ids, skip_special_tokens=True,
        ).strip()
        return text, {
            'input_tokens': input_tokens,
            'output_tokens': len(generated),
            'max_new_tokens': max_new_tokens,
            'finished_by_eos': bool(generated and generated[-1] in self.eos_ids),
            'enable_thinking': False,
            'thinking_detected': thinking_detected,
            'thinking_incomplete': thinking_incomplete,
            'checkpoint_type': str(self.dtype).removeprefix('torch.'),
            'device': self.device,
            'local_files_only': True,
        }

    @torch.inference_mode()
    def generate(self, messages, *, max_new_tokens=96):
        batch, input_tokens = self._generation_inputs(messages, max_new_tokens)
        generated = self._generate_tokens(batch, max_new_tokens)
        return self._generation_result(generated, input_tokens, max_new_tokens)

    @torch.inference_mode()
    def generate_stream(self, messages, *, max_new_tokens, on_text, stop_event, answer_prefix=""):
        """Emit visible fragments from the calling inference thread."""
        started = perf_counter()
        batch, input_tokens = self._generation_inputs(
            messages, max_new_tokens, answer_prefix=answer_prefix,
        )
        streamer = _VisibleTextStreamer(self.tokenizer, on_text, stop_event)
        stop = _StopOnInput(stop_event)
        skip = stop_event.is_set()
        if skip:
            generated = []
        else:
            # Once a fragment is delivered it cannot be recalled. Disallow opening
            # or closing a hidden thought block on this visible streaming path.
            suppressed = {self.think_start, self.think_end} - {*self.eos_ids, None}
            generated = self._generate_tokens(
                batch, max_new_tokens, streamer=streamer,
                stopping_criteria=StoppingCriteriaList([stop]),
                suppress_tokens=sorted(suppressed),
            )
        answer, metrics = self._generation_result(generated, input_tokens, max_new_tokens)
        first = streamer.first_fragment_at
        return answer, {
            **metrics,
            'first_fragment_seconds': None if first is None else first - started,
            'interrupted': skip or stop.observed,
        }
