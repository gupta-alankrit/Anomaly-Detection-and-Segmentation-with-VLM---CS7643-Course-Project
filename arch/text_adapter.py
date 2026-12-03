import torch
from torch import nn
import torch.nn.functional as F

NORMAL = ["a photo of a flawless {}.", "a photo of a perfect {}.",
          "a photo of an unblemished {}.", "a photo of a {} without defect."]
ANOMALOUS = ["a photo of a damaged {}.", "a photo of a broken {}.",
             "a photo of a {} with a defect.", "a photo of a {} with flaws."]

@torch.no_grad()
def encode_prompts(clip_model, tokenizer, category, device):
    """Frozen [2, 512]: row 0 = normal, row 1 = anomalous. Cache per category."""
    rows = []
    for templates in (NORMAL, ANOMALOUS):
        tok = tokenizer([t.format(category) for t in templates]).to(device)
        e = F.normalize(clip_model.encode_text(tok).float(), dim=-1)
        rows.append(F.normalize(e.mean(0), dim=-1))
    return torch.stack(rows)

class ClipPromptEncoder(nn.Module):
    def __init__(self, clip_model, tokenizer, device="cpu"):
        super().__init__()
        self.clip_model = clip_model
        self.tokenizer = tokenizer
        self.device = device
        self._cache: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def forward(self, categories: list[str]) -> torch.Tensor:
        """
        categories: list of B category strings (e.g., ["cashew", "pcb1", ...])
        returns: [B, 2, 512] normalized frozen prompt embeddings
        """
        batch_embeds = []
        for cat in categories:
            if cat not in self._cache:
                self._cache[cat] = encode_prompts(self.clip_model, self.tokenizer, cat, self.device)
            batch_embeds.append(self._cache[cat].to(self.device))
        return torch.stack(batch_embeds, dim=0)
