# arch/text_adapter.py
import contextlib
import torch
import torch.nn as nn
import torch.nn.functional as F

NORMAL = [
    "a photo of a flawless {}.",
    "a photo of a perfect {}.",
    "a photo of an unblemished {}.",
    "a photo of a {} without defect.",
]
ANOMALOUS = [
    "a photo of a damaged {}.",
    "a photo of a broken {}.",
    "a photo of a {} with a defect.",
    "a photo of a {} with flaws.",
]


@torch.no_grad()
def encode_prompts(dino_model, tokenizer, category: str, device) -> torch.Tensor:
    """Frozen [2, 1024] patch-aligned dino.txt embeddings: row 0 = normal, row 1 = anomalous."""
    first_param = next(dino_model.parameters(), None)
    model_device = first_param.device if first_param is not None else torch.device(device)
    model_dtype = first_param.dtype if first_param is not None else torch.float32
    use_autocast = model_device.type == "cuda" and model_dtype in (torch.bfloat16, torch.float16)
    autocast_ctx = (
        torch.autocast(device_type=model_device.type, dtype=model_dtype)
        if use_autocast
        else contextlib.nullcontext()
    )

    rows = []
    with autocast_ctx:
        for templates in (NORMAL, ANOMALOUS):
            prompts = [t.format(category) for t in templates]
            tok = tokenizer.tokenize(prompts) if hasattr(tokenizer, "tokenize") else tokenizer(prompts)
            tok = tok.to(model_device)
            text_emb = dino_model.encode_text(tok)
            # dino.txt outputs [N, 2048]: first half aligns to CLS, second half aligns to patch tokens.
            patch_aligned = text_emb[..., text_emb.shape[-1] // 2 :].float()
            e = F.normalize(patch_aligned, dim=-1)
            rows.append(F.normalize(e.mean(0), dim=-1))
    return torch.stack(rows)


class DinoPromptEncoder(nn.Module):
    def __init__(self, dino_model, tokenizer, device="cpu"):
        super().__init__()
        self.dino_model = dino_model
        self.tokenizer = tokenizer
        self.device = device
        self._cache: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def forward(self, categories: list[str]) -> torch.Tensor:
        """
        categories: list of B category strings (e.g., ["cashew", "pcb1", ...])
        returns: [B, 2, 1024] normalized frozen patch-aligned prompt embeddings
        """
        batch_embeds = []
        for cat in categories:
            if cat not in self._cache:
                self._cache[cat] = encode_prompts(self.dino_model, self.tokenizer, cat, self.device)
            batch_embeds.append(self._cache[cat].to(self.device))
        return torch.stack(batch_embeds, dim=0)


class QueryConditionedTextAdapter(nn.Module):
    def __init__(self, vis_dim=1024, text_dim=1024, llm_dim=2048, hidden=512, device="cpu"):
        super().__init__()
        self.text_dim = text_dim
        self.device = device
        self.ctx = nn.Sequential(
            nn.LayerNorm(3 * vis_dim),
            nn.Linear(3 * vis_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * text_dim),
        )
        nn.init.zeros_(self.ctx[-1].weight)
        nn.init.zeros_(self.ctx[-1].bias)
        self.to_llm = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, llm_dim))
        self.slot = nn.Parameter(torch.zeros(2, llm_dim))  # normal / anomalous slot ids
        self.to(self.device)

    def forward(self, xq, dx, text):
        # xq, dx: [B, N, C]; text: [B, 2, D] frozen
        g = torch.cat([xq.mean(1), dx.mean(1), dx.amax(1)], dim=-1)
        delta = self.ctx(g).view(-1, 2, self.text_dim)
        adapted = F.normalize(text + delta, dim=-1)               # [B, 2, D]
        return adapted, self.to_llm(adapted) + self.slot          # tokens: [B, 2, llm_dim]


def align_loss(pooled_proj, text, labels, scale=100.0):
    """pooled_proj [B, D] (patch-aligned DINOv2 / dino.txt pooled embedding)."""
    logits = scale * (F.normalize(pooled_proj, dim=-1).unsqueeze(1) * text).sum(-1)  # [B, 2]
    return F.cross_entropy(logits, labels)
