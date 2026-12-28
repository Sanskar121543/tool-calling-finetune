"""Batched greedy generation with a KV cache that rows can join and leave."""
import torch
from transformers import DynamicCache


class TorchBackend:
    def __init__(self, model, pad_id):
        self.model = model.eval()
        self.pad_id = pad_id
        self._reset()

    def _reset(self):
        self.keys = self.values = None  # per layer: (batch, heads, length, head_dim)
        self.mask = None                # (batch, length); 0 marks left padding
        self.positions = None           # (batch,) position of each row's next token

    @property
    def size(self):
        return 0 if self.mask is None else len(self.mask)

    def _forward(self, input_ids, mask, position_ids, cache):
        output = self.model(input_ids=input_ids, attention_mask=mask, position_ids=position_ids,
                            past_key_values=cache, use_cache=True, logits_to_keep=1)
        keys = [layer.keys for layer in cache.layers]
        values = [layer.values for layer in cache.layers]
        return output.logits[:, -1].argmax(-1).tolist(), keys, values

    @torch.inference_mode()
    def prefill(self, prompts):
        device = self.model.device
        width = max(map(len, prompts))
        input_ids = torch.tensor([[self.pad_id] * (width - len(p)) + p for p in prompts], device=device)
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=device)
        position_ids = (mask.cumsum(-1) - 1).clamp(min=0)
        tokens, keys, values = self._forward(input_ids, mask, position_ids, DynamicCache())
        self._append(keys, values, mask, torch.tensor([len(p) for p in prompts], device=device))
        return tokens

    def _append(self, keys, values, mask, positions):
        if self.mask is None:
            self.keys, self.values, self.mask, self.positions = keys, values, mask, positions
            return
        width = max(self.mask.shape[1], mask.shape[1])

        def pad_cache(t):
            return torch.nn.functional.pad(t, (0, 0, width - t.shape[2], 0))

        def pad_mask(t):
            return torch.nn.functional.pad(t, (width - t.shape[1], 0))

        self.keys = [torch.cat([pad_cache(a), pad_cache(b)]) for a, b in zip(self.keys, keys)]
        self.values = [torch.cat([pad_cache(a), pad_cache(b)]) for a, b in zip(self.values, values)]
        self.mask = torch.cat([pad_mask(self.mask), pad_mask(mask)])
        self.positions = torch.cat([self.positions, positions])

    @torch.inference_mode()
    def decode(self, tokens):
        device = self.model.device
        cache = DynamicCache()
        for layer, (key, value) in enumerate(zip(self.keys, self.values)):
            cache.update(key, value, layer)
        self.mask = torch.nn.functional.pad(self.mask, (0, 1), value=1)
        input_ids = torch.tensor(tokens, device=device)[:, None]
        tokens, self.keys, self.values = self._forward(input_ids, self.mask, self.positions[:, None], cache)
        self.positions = self.positions + 1
        return tokens

    def keep(self, rows):
        if not rows:
            self._reset()
            return
        index = torch.tensor(rows, device=self.mask.device)
        self.mask = self.mask[index]
        # Drop columns that are now padding in every remaining row.
        start = int(self.mask.any(0).int().argmax())
        self.mask = self.mask[:, start:]
        self.keys = [k[index][:, :, start:] for k in self.keys]
        self.values = [v[index][:, :, start:] for v in self.values]
        self.positions = self.positions[index]
