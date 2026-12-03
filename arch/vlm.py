"""The text branch: Qwen3-VL with a LoRA.

Input: a healthy reference image, the query image and a question.
Output: `Yes. This {name} has a defect: {types}. <SEG>` or `No. This {name} has no defect.`

Three things are read from the model:
  * the Yes/No score  = log p(Yes) - log p(No) at the first answer position,
  * the written text  (defect type),
  * the <SEG> state   = last-layer hidden state at the <SEG> token, later the prompt of the mask head.
"""
import time

import numpy as np

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from torch import nn
from transformers import AutoModelForImageTextToText, AutoProcessor

import config
from config import DATA_ROOTS, HF_CACHE, NAMES


class AnomalyVLM:
    def __init__(self, records, types, settings, use_reference=True, use_type=True, checkpoint=None, lora=True,
                 device="cuda"):
        """records / types: {dataset: ...} from data.datasets.
        use_reference=False shows only the query image. use_type=False drops the defect type from the answer.
        checkpoint: folder of a saved LoRA. lora=False keeps the original model (zero-shot).
        """
        self.records, self.types, self.cfg, self.device = records, types, settings, device
        self.use_reference = use_reference
        self.answer_defect = config.ANSWER_DEFECT_WITH_TYPE if use_type else config.ANSWER_DEFECT_NO_TYPE
        self.forced_start = config.FORCED_START_WITH_TYPE if use_type else config.FORCED_START_NO_TYPE

        kwargs = dict(cache_dir=str(HF_CACHE))   # set HF_HUB_OFFLINE=1 to use only the files already downloaded
        self.processor = AutoProcessor.from_pretrained(settings["model_id"], **kwargs)
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(settings["model_id"], dtype=torch.bfloat16, **kwargs)
        self.model.to(device).requires_grad_(False)

        self.peft_model = None
        if lora and checkpoint:
            self.peft_model = PeftModel.from_pretrained(self.model, str(checkpoint), is_trainable=True)
        elif lora:
            targets = [n for n, m in self.model.named_modules()
                       if "language_model" in n and n.split(".")[-1] in settings["lora_targets"]
                       and isinstance(m, nn.Linear)]
            self.peft_model = get_peft_model(self.model, LoraConfig(
                r=settings["lora_rank"], lora_alpha=settings["lora_alpha"], lora_dropout=settings["lora_dropout"],
                target_modules=targets))

        self.seg_id = self.tokenizer.convert_tokens_to_ids(settings["seg_token"])
        self.yes_ids = self._single_tokens(settings["yes_tokens"])
        self.no_ids = self._single_tokens(settings["no_tokens"])
        self.head = self.model.lm_head.weight

    def _single_tokens(self, words):
        ids = [self.tokenizer.encode(w, add_special_tokens=False) for w in words]
        assert all(len(t) == 1 for t in ids), "Yes/No must be single tokens."
        return torch.tensor([t[0] for t in ids], device=self.device)

    def trainable_parameters(self):
        return [p for p in self.peft_model.parameters() if p.requires_grad]

    def train(self):
        self.peft_model.train()

    def eval(self):
        (self.peft_model or self.model).eval()

    def save(self, folder):
        self.peft_model.save_pretrained(folder)

    # ---------------------------------------------------------------- prompt and answer
    def photo(self, dataset, row):
        with Image.open(DATA_ROOTS[dataset] / self.records[dataset][row]["image"]) as im:
            im = im.convert("RGB")
            scale = min(1, self.cfg["image_long_side"] / max(im.size))
            if scale < 1:
                return im.resize((round(im.width * scale), round(im.height * scale)), Image.Resampling.BICUBIC)
            return im.copy()

    def chat(self, dataset, query, reference, name):
        refs = np.atleast_1d(reference) if self.use_reference else []
        images = [self.photo(dataset, int(row)) for row in refs]
        prompt = config.PROMPT_NO_REFERENCE
        if len(refs) == 1:
            prompt = config.PROMPT_WITH_REFERENCE
        elif len(refs) > 1:
            prompt = (f"The first {len(refs)} images show normal samples of {{name}} with no defects. "
                      "Does the last image show {name} with any defect or anomaly? Answer Yes or No, then describe it.")
        images.append(self.photo(dataset, query))
        content = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": prompt.format(name=name)})
        return [{"role": "user", "content": content}]

    def answer(self, dataset, query, name):
        r = self.records[dataset][query]
        if r["label"] != "anomaly":
            return config.ANSWER_HEALTHY.format(name=name)
        defect_type = self.types[dataset][r["image"]]
        template = self.answer_defect if defect_type else config.ANSWER_DEFECT_NO_TYPE
        return template.format(name=name, types=defect_type, seg=self.cfg["seg_token"])

    def _encode(self, chats, generation_prompt):
        return self.processor.apply_chat_template(
            chats, add_generation_prompt=generation_prompt, tokenize=True, return_dict=True, return_tensors="pt",
            processor_kwargs=dict(padding=True)).to(self.device)

    def clean(self, token_ids):
        text = self.tokenizer.decode(token_ids, skip_special_tokens=False).split("<|im_end|>")[0]
        return text.replace(self.cfg["seg_token"], "<SEG>").strip()

    # ---------------------------------------------------------------- training loss
    def text_loss(self, dataset, items):
        """items: (category, query row, reference row, named).

        Next-token cross-entropy on the answer, with the first token (Yes/No) weighted more.
        Returns the loss per example and the first-token logits.
        """
        chats, targets = [], []
        for category, query, reference, named in items:
            name = NAMES[category] if named else self.cfg["unnamed"]
            answer = self.answer(dataset, query, name)
            chats.append(self.chat(dataset, query, reference, name)
                         + [{"role": "assistant", "content": [{"type": "text", "text": answer}]}])
            targets.append(self.tokenizer.encode(answer + "<|im_end|>", add_special_tokens=False))
        inputs = self._encode(chats, generation_prompt=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = self.model.model(**inputs).last_hidden_state

        losses, first = [], []
        for row, target in enumerate(targets):
            # Rows are left-padded, so the answer ends one token before the end of every row.
            n = len(target)
            assert inputs["input_ids"][row, -1 - n:-1].tolist() == target, "Answer tokens are not where expected."
            logits = hidden[row, -2 - n:-2].float() @ self.head.float().T
            weight = torch.ones(n, device=self.device)
            weight[0] = self.cfg["first_token_weight"]
            token_loss = F.cross_entropy(logits, torch.tensor(target, device=self.device), reduction="none")
            losses.append((token_loss * weight).sum() / weight.sum())
            first.append(logits[0].detach())
        return torch.stack(losses), torch.stack(first)

    def yes_score(self, logits):
        """Positive means Yes (defect)."""
        return torch.logsumexp(logits[:, self.yes_ids], 1) - torch.logsumexp(logits[:, self.no_ids], 1)

    # ---------------------------------------------------------------- scoring
    @torch.inference_mode()
    def score_pairs(self, dataset, pairs, file, tag, step):
        """Yes/No score, written text and <SEG> state of every pair. One generation per pair.

        The answer is started with `Yes. This {name} has a defect:` so that <SEG> is always written;
        the model's own decision is the Yes/No score at the first answer position of the same pass.
        Results are cached in `file` (dict of state, score, found, text keyed by pair number).
        """
        store = torch.load(file, weights_only=False) if file.exists() else None
        if store is None or store["step"] != step:
            store = dict(step=step, state={}, score={}, found={}, text={})
        todo = [n for n in range(len(pairs["query"])) if n not in store["state"]]
        self.eval()

        # One category per batch, so every row has the same forced start.
        batches = []
        for category in sorted(set(pairs["category"])):
            rows = [n for n in todo if pairs["category"][n] == category]
            batches += [rows[j:j + self.cfg["eval_batch"]] for j in range(0, len(rows), self.cfg["eval_batch"])]

        began = time.time()
        for k, part in enumerate(batches):
            name = NAMES[pairs["category"][part[0]]]
            chats = [self.chat(dataset, int(pairs["query"][n]), pairs["reference"][n], name) for n in part]
            inputs = self._encode(chats, generation_prompt=True)
            start = self.tokenizer.encode(self.forced_start.format(name=name), add_special_tokens=False)
            full = self.tokenizer.encode(self.answer_defect.format(name=name, types="scratch", seg=self.cfg["seg_token"]),
                                         add_special_tokens=False)
            assert full[:len(start)] == start, "The forced start is not tokenized like the start of a trained answer."

            # Append the forced start to every per-token tensor (text tokens: type 0, attended).
            add = torch.tensor(start, device=self.device).expand(len(part), -1)
            before = inputs["input_ids"].shape[1]
            for key, value in list(inputs.items()):
                if key != "input_ids" and torch.is_tensor(value) and value.dim() == 2 and value.shape == (len(part), before):
                    fill = torch.ones_like(add) if key == "attention_mask" else torch.zeros_like(add)
                    inputs[key] = torch.cat([value, fill.to(value.dtype)], 1)
            inputs["input_ids"] = torch.cat([inputs["input_ids"], add], 1)
            length = before + len(start)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                g = self.model.generate(**inputs, max_new_tokens=self.cfg["forced_new_tokens"], do_sample=False,
                                        output_hidden_states=True, return_dict_in_generate=True)
            written = g.sequences[:, length:]
            first_answer = g.hidden_states[0][-1][:, length - len(start) - 1]
            score = self.yes_score(first_answer.float() @ self.head.float().T).tolist()
            for b, n in enumerate(part):
                spot = (written[b] == self.seg_id).nonzero().flatten()
                found = len(spot) > 0 and int(spot[0]) + 1 < len(g.hidden_states)
                at = int(spot[0]) + 1 if found else len(g.hidden_states) - 1   # the step whose input token is <SEG>
                store["state"][n] = g.hidden_states[at][-1][b, -1].float().cpu().half()
                store["score"][n] = score[b]
                store["found"][n] = bool(found)
                store["text"][n] = self.clean(written[b])
            if (k + 1) % 40 == 0 or k + 1 == len(batches):
                torch.save(store, file)
                print(f"{tag}: {k + 1}/{len(batches)} batches · {(time.time() - began) / 60:.1f} min", flush=True)
        return store

    @torch.inference_mode()
    def write(self, dataset, pairs, rows, named):
        """Free generation (no forced start). Returns (pair number, name used, text) per row."""
        self.eval()
        result = []
        for j in range(0, len(rows), self.cfg["eval_batch"]):
            part = rows[j:j + self.cfg["eval_batch"]]
            names = [NAMES[pairs["category"][n]] if named else self.cfg["unnamed"] for n in part]
            chats = [self.chat(dataset, int(pairs["query"][n]), pairs["reference"][n], name)
                     for n, name in zip(part, names)]
            inputs = self._encode(chats, generation_prompt=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                produced = self.model.generate(**inputs, max_new_tokens=self.cfg["max_new_tokens"], do_sample=False)
            for n, name, sequence in zip(part, names, produced[:, inputs["input_ids"].shape[1]:]):
                result.append((n, name, self.clean(sequence)))
        return result
