"""Text XAI metrics with raw values and normalized higher-is-better scores."""

import math
import numpy as np
import torch
from scipy.stats import kendalltau, spearmanr

from backend.core.pnpxai_adapter import normalize_attribution


class TextTokenMetrics:
    """Evaluate token explanations on content tokens only.

    Signed explainers use signed relevance for perturbation ranking and correlation;
    directionless explainers use absolute relevance. Specials and padding are excluded.
    """
    def __init__(self, input_ids, tokenizer, text=None, prediction_model=None, embedding_layer=None):
        self.input_ids = input_ids
        self.tokenizer = tokenizer
        self.text = text
        self.prediction_model = prediction_model
        self.embedding_layer = embedding_layer
        special_ids = set(tokenizer.all_special_ids)
        self.positions = np.array(
            [i for i, token_id in enumerate(input_ids[0].tolist())
             if token_id not in special_ids and token_id != tokenizer.pad_token_id], dtype=np.intp,
        )

    def token_scores(self, attribution):
        if attribution is None:
            return None
        source = attribution.detach().to(torch.float64) if torch.is_tensor(attribution) else attribution
        scores = normalize_attribution(source, task="text").reshape(-1)
        if scores.size != self.input_ids.shape[1] or not np.isfinite(scores).all():
            return None
        return scores

    @staticmethod
    def _metric(raw, transform):
        if raw is None or not math.isfinite(float(raw)):
            return {"raw": None, "score": None}
        score = transform(float(raw))
        return {"raw": float(raw), "score": float(np.clip(score, 0.0, 1.0))}

    def compactness(self, attribution):
        values = self.token_scores(attribution)
        if values is None or not self.positions.size:
            return None
        mass = np.abs(values[self.positions])
        total = mass.sum()
        if total <= 0 or not np.isfinite(total):
            return None
        p = mass / total
        p = p[p > 0]
        entropy = float(-np.sum(p * np.log(p)))
        return self._metric(entropy, lambda h: 1.0 if self.positions.size <= 1 else 1 - h / np.log(self.positions.size))

    def _logits(self, ids):
        if self.prediction_model is None:
            raise ValueError("Prediction model is unavailable")
        try:
            device = next(self.prediction_model.parameters()).device
        except StopIteration:
            device = ids.device
        pad_id = self.tokenizer.pad_token_id
        mask = torch.ones_like(ids, device=device) if pad_id is None else (ids.to(device) != pad_id).long()
        with torch.no_grad():
            out = self.prediction_model(input_ids=ids.to(device), attention_mask=mask)
        return out.logits if hasattr(out, "logits") else out[0] if isinstance(out, (tuple, list)) else out

    def _prob(self, ids, target):
        logits = self._logits(ids)
        return float(torch.softmax(logits, dim=-1)[0, int(target)].detach().cpu())

    def _deleted_ids(self, positions):
        removed = set(int(x) for x in positions)
        keep = [i for i in range(self.input_ids.shape[1]) if i not in removed]
        ids = self.input_ids[:, keep]
        if self.tokenizer.pad_token_id is not None:
            ids = torch.nn.functional.pad(ids, (0, self.input_ids.shape[1] - ids.shape[1]), value=self.tokenizer.pad_token_id)
        return ids

    def faithfulness(self, attribution, target, signed=True):
        values = self.token_scores(attribution)
        if values is None or not self.positions.size:
            return None
        relevance = values[self.positions] if signed else np.abs(values[self.positions])
        # Ferret's comprehensiveness implementation only ranks positive contributors.
        positive = relevance > 0
        order_positions = self.positions[positive]
        relevance = relevance[positive]
        if not len(order_positions):
            return self._metric(0.0, lambda x: (x + 1) / 2)
        order = order_positions[np.argsort(-relevance, kind="stable")]
        try:
            base = self._prob(self.input_ids, target)
            drops = []
            for fraction in (0.05, 0.10, 0.20, 0.50):
                count = max(1, int(math.ceil(len(order) * fraction)))
                drops.append(base - self._prob(self._deleted_ids(order[:count]), target))
            raw = float(np.mean(drops))
            return self._metric(raw, lambda x: (x + 1) / 2)
        except Exception:
            return None

    def correctness(self, attribution, target, signed=True):
        values = self.token_scores(attribution)
        if values is None or len(self.positions) < 2:
            return None
        try:
            baseline = self._prob(self.input_ids, target)
            loo = np.array([baseline - self._prob(self._deleted_ids([i]), target) for i in self.positions])
            attr = values[self.positions] if signed else np.abs(values[self.positions])
            if not np.isfinite(loo).all() or np.ptp(loo) == 0 or np.ptp(attr) == 0:
                return None
            tau = float(kendalltau(attr, loo, variant="b").statistic)
            return self._metric(tau, lambda x: (x + 1) / 2)
        except Exception:
            return None

    def robustness(self, explainer, model, inputs, target, attribution, signed=True, postprocessor=None):
        """Case-only meaning-preserving perturbations, retaining same-class variants."""
        base = self.token_scores(attribution)
        if base is None or self.text is None or self.prediction_model is None or len(self.positions) < 2:
            return None
        originals = base[self.positions] if signed else np.abs(base[self.positions])
        variants = []
        # Change the case of one interior ASCII letter at a time; this preserves words
        # while exercising tokenization/model invariance. Alignment requires equal token count.
        for match in __import__("re").finditer(r"[A-Za-z]{3,}", self.text):
            index = match.start() + 1
            ch = self.text[index]
            changed = ch.upper() if ch.islower() else ch.lower()
            variant = self.text[:index] + changed + self.text[index + 1:]
            try:
                ids = self.tokenizer(variant, return_tensors="pt", truncation=True, max_length=self.input_ids.shape[1])["input_ids"]
                if ids.shape[1] != self.input_ids.shape[1]:
                    continue
                perturbed_positions = np.array([i for i, token_id in enumerate(ids[0].tolist())
                    if token_id not in set(self.tokenizer.all_special_ids) and token_id != self.tokenizer.pad_token_id], dtype=np.intp)
                if not np.array_equal(perturbed_positions, self.positions):
                    continue
                if int(self._logits(ids).argmax(dim=-1)[0]) != int(target):
                    continue
                if inputs.is_floating_point():
                    layer = self.embedding_layer or getattr(model, "embedding_layer", None)
                    if layer is None:
                        continue
                    perturbed = layer(ids.to(inputs.device)).detach().requires_grad_(True)
                else:
                    perturbed = ids.to(inputs.device)
                try:
                    attr = explainer.attribute(perturbed, torch.as_tensor([target], device=inputs.device))
                except TypeError:
                    attr = explainer.attribute(inputs=perturbed, targets=torch.as_tensor([target], device=inputs.device))
                if postprocessor is not None:
                    attr = postprocessor(attr)
                scores = self.token_scores(attr)
                if scores is not None:
                    token_scores = scores[self.positions] if signed else np.abs(scores[self.positions])
                    variants.append(token_scores)
            except Exception:
                continue
            if len(variants) >= 3:
                break
        if not variants:
            return None
        try:
            rhos = [float(spearmanr(originals, item).statistic) for item in variants]
            rhos = [x for x in rhos if math.isfinite(x)]
            return self._metric(float(np.mean(rhos)), lambda x: (x + 1) / 2) if rhos else None
        except Exception:
            return None
