"""The model_experimentation OpenCLIP head with FlawTrace's cached Qwen <SEG> states."""
import open_clip
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image, ImageOps
from torch import nn

from arch.clip_mask_head import ClipMaskHead
from arch.composite_features import CompositeFeatures
from arch.text_adapter import ClipPromptEncoder
from config import DATA_ROOTS, NAMES

MODEL = "hf-hub:laion/CLIP-ViT-B-16-laion2B-s34B-b88K"


class ClipInputs:
    def __init__(self, records, multiscale, device):
        model, _, transform = open_clip.create_model_and_transforms(MODEL)
        norm = next(t for t in transform.transforms if isinstance(t, T.Normalize))
        preprocess = T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
                                T.ToTensor(), norm])
        self.scales = (224, 112, 64) if multiscale else (224,)
        self.encoder = CompositeFeatures(model, preprocess, device, self.scales)
        self.prompts = ClipPromptEncoder(model, open_clip.get_tokenizer(MODEL), device)
        self.records = records

    def batch(self, dataset, queries, references):
        records = self.records[dataset]

        def image(row):
            with Image.open(DATA_ROOTS[dataset] / records[row]["image"]) as im:
                side = max(im.size)
                return ImageOps.expand(im.convert("RGB"), (0, 0, side - im.width, side - im.height))

        queries_rgb = [image(q) for q in queries]
        refs_rgb = [[image(r) for r in rows] for rows in references.reshape(len(queries), -1)]
        features = self.encoder(queries_rgb, refs_rgb)
        text = self.prompts([NAMES[records[q]["object"]] for q in queries])
        return features, text


class ClipDecoder(nn.Module):
    def __init__(self, seg_width, n_scales):
        super().__init__()
        # Only the context projection feeds the mask head in this pipeline.
        self.context = nn.Sequential(nn.LayerNorm(3 * 768), nn.Linear(3 * 768, 512), nn.GELU(),
                                     nn.Linear(512, 2 * 512))
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)
        self.decoder = ClipMaskHead(seg_width, 512, (1.,) * n_scales)

    def new_parameters(self):
        return list(self.parameters())

    def forward(self, features, text, seg):
        q, residual, patches, distance = features
        pooled = torch.cat([q.mean(1), residual.mean(1), residual.amax(1)], dim=-1)
        adapted = F.normalize(text + self.context(pooled).reshape_as(text), dim=-1)
        return self.decoder(patches, adapted, distance, seg, (14, 14), (256, 256))[:, 0]
