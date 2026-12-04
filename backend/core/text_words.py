"""Word alignment, explainer-aware attribution pooling, and word-level metrics."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from scipy.stats import kendalltau, spearmanr
from pnpxai.explainers.utils.feature_masks import FeatureMaskFunction

UNSIGNED_TEXT_EXPLAINERS = {"Gradient", "SmoothGrad", "VarGrad", "AttentionRollout", "GradCam", "GuidedGradCam"}


@dataclass
class TextWordLayout:
    tokens: list[str]
    words: list[str]
    token_to_word: list[int]
    word_positions: list[list[int]]
    special_mask: list[bool]
    offsets: list[tuple[int, int]]

    @property
    def fixed_mask(self) -> list[bool]:
        """Special and unaligned positions stay fixed; neither is a word feature."""
        return [special or word_index < 0
                for special, word_index in zip(self.special_mask, self.token_to_word)]


def make_word_layout(text: str, token_ids, tokens: list[str], tokenizer,
                     offsets=None, special_tokens_mask=None) -> TextWordLayout:
    ids = token_ids.detach().cpu().reshape(-1).tolist() if torch.is_tensor(token_ids) else list(token_ids)
    specials = set(getattr(tokenizer, "all_special_ids", []) or [])
    pad_id = getattr(tokenizer, "pad_token_id", None)
    special = []
    for i in range(len(ids)):
        is_special = int(ids[i]) in specials or (pad_id is not None and int(ids[i]) == int(pad_id))
        if special_tokens_mask is not None and i < len(special_tokens_mask):
            is_special = is_special or bool(special_tokens_mask[i])
        special.append(is_special)
    if offsets is None:
        token_offsets = [(0, 0)] * len(ids)
    else:
        token_offsets = [tuple(map(int, pair)) for pair in offsets]

    matches = list(re.finditer(r"\S+", text))
    words = [match.group(0) for match in matches]
    spans = [(match.start(), match.end()) for match in matches]
    token_to_word = [-1] * len(ids)
    groups: list[list[int]] = [[] for _ in words]

    for token_index, (start, end) in enumerate(token_offsets[:len(ids)]):
        if special[token_index] or end <= start:
            continue
        overlaps = [max(0, min(end, word_end) - max(start, word_start)) for word_start, word_end in spans]
        if overlaps and max(overlaps) > 0:
            word_index = int(np.argmax(overlaps))
            token_to_word[token_index] = word_index
            groups[word_index].append(token_index)

    # Slow tokenizers may not expose offsets. Reconstruct WordPiece/SentencePiece
    # groups as a fallback while preserving special-token positions.
    if not any(groups) and words:
        word_index = -1
        marker_style = any(token.startswith(("▁", "Ġ")) for token in tokens)
        for token_index, token in enumerate(tokens[:len(ids)]):
            if special[token_index]:
                continue
            starts_word = token.startswith(("▁", "Ġ")) if marker_style else not token.startswith("##")
            if starts_word:
                word_index += 1
            if word_index < 0:
                word_index = 0
            if word_index < len(words):
                token_to_word[token_index] = word_index
                groups[word_index].append(token_index)

    # Drop whitespace-only words truncated out by the tokenizer.
    kept = [(word, positions) for word, positions in zip(words, groups) if positions]
    kept_words = [word for word, _ in kept]
    kept_groups = [positions for _, positions in kept]
    token_to_word = [-1] * len(ids)
    for word_index, positions in enumerate(kept_groups):
        for token_index in positions:
            token_to_word[token_index] = word_index
    special = (special + [True] * len(ids))[:len(ids)]
    token_offsets = (token_offsets + [(0, 0)] * len(ids))[:len(ids)]
    return TextWordLayout(tokens[:len(ids)], kept_words, token_to_word, kept_groups, special, token_offsets)


def word_feature_ids(layout: TextWordLayout, *, device=None) -> torch.Tensor:
    """Same feature id for all subwords of a word; specials have fixed unique ids."""
    next_special = len(layout.words)
    values = []
    for i, word_id in enumerate(layout.token_to_word):
        if word_id >= 0:
            values.append(word_id)
        else:
            values.append(next_special)
            next_special += 1
    return torch.tensor([values], dtype=torch.long, device=device)


def pool_embedding_attribution(raw, method: str) -> tuple[torch.Tensor, str]:
    """Return a per-token score without normalizing it, using method-appropriate pooling."""
    values = raw if torch.is_tensor(raw) else torch.as_tensor(raw)
    values = values.detach()
    if values.ndim == 3:
        values = values[0]
        if method in {"IntegratedGradients", "GradientXInput", "LRPUniformEpsilon", "LRP", "RAP",
                      "LRPEpsilonPlus", "LRPEpsilonGammaBox", "LRPEpsilonAlpha2Beta1"}:
            return values.sum(dim=-1), "signed"
        if method == "Gradient":
            return torch.linalg.vector_norm(values, ord=2, dim=-1), "unsigned"
        if method == "SmoothGrad":
            return torch.linalg.vector_norm(values, ord=2, dim=-1), "unsigned"
        if method == "VarGrad":
            return values.mean(dim=-1), "unsigned"
        if method in {"AttentionRollout", "GradCam", "GuidedGradCam"}:
            return values.abs().mean(dim=-1), "unsigned"
        # Generic embedding methods retain sign and use the additive token sum.
        return values.sum(dim=-1), "signed"
    if values.ndim == 2:
        values = values[0]
    if values.ndim != 1:
        values = values.reshape(-1)
    direction = "unsigned" if method in UNSIGNED_TEXT_EXPLAINERS else "signed"
    if direction == "unsigned":
        values = values.abs()
    return values, direction


def aggregate_words(token_scores: torch.Tensor | np.ndarray, layout: TextWordLayout,
                    directionality: str, *, method: str | None = None,
                    already_word_level=False) -> np.ndarray:
    scores = token_scores.detach().cpu().numpy() if torch.is_tensor(token_scores) else np.asarray(token_scores)
    scores = scores.reshape(-1)
    if already_word_level:
        return scores[:len(layout.words)].astype(np.float64, copy=True)
    word_values = []
    for positions in layout.word_positions:
        valid = [index for index in positions if index < scores.size and not layout.special_mask[index]]
        if not valid:
            word_values.append(0.0)
        else:
            # Captum expands one grouped LIME/SHAP coefficient back onto each member
            # token. Average those copies so the word keeps one feature coefficient;
            # all genuinely token-additive maps sum their subword contributions.
            reducer = np.mean if method in {"Lime", "KernelShap"} else np.sum
            word_values.append(float(reducer(scores[valid])))
    return np.asarray(word_values, dtype=np.float64)


def normalize_word_attribution(values: np.ndarray, directionality: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).copy()
    if not np.isfinite(values).all():
        values[~np.isfinite(values)] = 0.0
    scale = float(np.max(np.abs(values), initial=0.0))
    if scale <= 0.0:
        return np.zeros_like(values)
    normalized = values / scale
    if directionality == "unsigned":
        normalized = np.clip(np.abs(normalized), 0.0, 1.0)
    return normalized


def word_data(layout: TextWordLayout, token_scores, word_scores, normalized, directionality):
    token_values = token_scores.detach().cpu().reshape(-1).tolist() if torch.is_tensor(token_scores) else np.asarray(token_scores).reshape(-1).tolist()
    return {
        "tokens": layout.tokens,
        "token_attributions": [float(x) if math.isfinite(float(x)) else 0.0 for x in token_values],
        "words": layout.words,
        "word_attributions": [float(x) for x in np.asarray(word_scores).reshape(-1)],
        "normalized_word_attributions": [float(x) for x in np.asarray(normalized).reshape(-1)],
        "directionality": directionality,
    }


def compute_embedding_attribution(method: str, model, inputs: torch.Tensor, target: torch.Tensor,
                                  layout: TextWordLayout, explainer=None) -> torch.Tensor:
    """Gradient-family text attributions with method-specific baselines/noise masks."""
    from captum.attr import InputXGradient, IntegratedGradients, Saliency

    special = torch.tensor(layout.fixed_mask, dtype=torch.bool, device=inputs.device).view(1, -1, 1)
    if method == "Gradient":
        return Saliency(model).attribute(inputs, target=target, abs=False)
    if method == "GradientXInput":
        return InputXGradient(model).attribute(inputs, target=target)
    if method == "IntegratedGradients":
        baseline = torch.zeros_like(inputs)
        baseline = torch.where(special, inputs, baseline)
        steps = int(getattr(explainer, "n_steps", 50))
        return IntegratedGradients(model).attribute(
            inputs, baselines=baseline, target=target, n_steps=steps, internal_batch_size=8,
        )
    if method not in {"SmoothGrad", "VarGrad"}:
        raise ValueError(f"Not a gradient-family text explainer: {method}")

    count = max(1, int(getattr(explainer, "n_iter", 20)))
    noise_level = float(getattr(explainer, "noise_level", 0.1))
    scale = inputs.detach().std(unbiased=False) * noise_level
    gradients = []
    for _ in range(count):
        noise = torch.randn_like(inputs) * scale
        noise = noise.masked_fill(special, 0.0)
        noisy = (inputs.detach() + noise).requires_grad_(True)
        output = model(noisy)
        score = output[torch.arange(output.shape[0], device=output.device), target.long()].sum()
        gradients.append(torch.autograd.grad(score, noisy, retain_graph=False)[0].detach())
    stacked = torch.stack(gradients)
    if method == "SmoothGrad":
        return stacked.mean(dim=0)
    return stacked.var(dim=0, unbiased=False)


def compute_word_perturbation_attribution(inputs: torch.Tensor, target: torch.Tensor, model,
                                          baseline_embedding: torch.Tensor,
                                          layout: TextWordLayout, method: str,
                                          window_words: int = 3, baseline_mode: str = "mask") -> torch.Tensor:
    """Return per-token values whose sum within each word equals that word's effect."""
    if inputs.ndim != 3 or inputs.shape[0] != 1:
        raise ValueError("Word perturbation explainers expect one (1,L,D) embedding sequence.")
    baseline = baseline_embedding.to(device=inputs.device, dtype=inputs.dtype).expand_as(inputs)
    if baseline_mode == "zero":
        baseline = torch.zeros_like(inputs)
    special = torch.tensor(layout.fixed_mask, dtype=torch.bool, device=inputs.device).view(1, -1, 1)
    baseline = torch.where(special, inputs, baseline)
    model.eval()
    with torch.no_grad():
        output = model(inputs)
        base_score = output[0, int(target.item())]

    word_effects = torch.zeros(len(layout.words), dtype=inputs.dtype, device=inputs.device)
    if method == "TextFeatureAblation":
        windows = [[i] for i in range(len(layout.words))]
    else:
        width = max(1, min(int(window_words), len(layout.words)))
        windows = [list(range(start, start + width)) for start in range(max(0, len(layout.words) - width + 1))]
        if len(layout.words) and not windows:
            windows = [list(range(len(layout.words)))]

    counts = torch.zeros_like(word_effects)
    for word_indices in windows:
        positions = [p for word in word_indices for p in layout.word_positions[word]]
        if not positions:
            continue
        edited = inputs.detach().clone()
        edited[:, positions, :] = baseline[:, positions, :]
        with torch.no_grad():
            output = model(edited)
            effect = base_score - output[0, int(target.item())]
        share = effect / max(1, len(word_indices))
        for word_index in word_indices:
            word_effects[word_index] += share
            counts[word_index] += 1
    if method == "TextOcclusion":
        word_effects = word_effects / counts.clamp_min(1)

    token_values = torch.zeros(inputs.shape[1], dtype=inputs.dtype, device=inputs.device)
    for word_index, positions in enumerate(layout.word_positions):
        if positions:
            token_values[positions] = word_effects[word_index] / len(positions)
    return token_values.unsqueeze(0)


class WordFeatureMask(FeatureMaskFunction):
    """PnPXAI-compatible callable feature mask for word-grouped token ids."""
    def __init__(self, layout: TextWordLayout):
        super().__init__()
        self.layout = layout

    def __call__(self, inputs):
        return word_feature_ids(self.layout, device=inputs.device).expand(inputs.shape[0], -1)


class WordTextMetrics:
    """Text XAI evaluation at whitespace word level; specials/padding never enter."""
    def __init__(self, input_ids, tokenizer, layout: TextWordLayout, text=None,
                 prediction_model=None):
        self.input_ids = input_ids.detach().clone()
        self.tokenizer = tokenizer
        self.layout = layout
        self.text = text or ""
        self.prediction_model = prediction_model

    @staticmethod
    def _metric(raw, transform):
        if raw is None or not math.isfinite(float(raw)):
            return {"raw": None, "score": None}
        return {"raw": float(raw), "score": float(np.clip(transform(float(raw)), 0.0, 1.0))}

    def _prob(self, ids, target):
        device = next(self.prediction_model.parameters()).device
        ids = ids.to(device)
        pad = self.tokenizer.pad_token_id
        mask = torch.ones_like(ids) if pad is None else (ids != pad).long()
        with torch.no_grad():
            output = self.prediction_model(input_ids=ids, attention_mask=mask)
            logits = output.logits if hasattr(output, "logits") else output[0]
            return float(torch.softmax(logits, dim=-1)[0, int(target)].cpu())

    def _delete_words(self, word_indices):
        ids = self.input_ids.clone()
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.unk_token_id
        if pad is None:
            return None
        for word_index in word_indices:
            for token_index in self.layout.word_positions[int(word_index)]:
                ids[0, token_index] = pad
        return ids

    def compactness(self, word_attributions):
        values = np.asarray(word_attributions, dtype=np.float64).reshape(-1)
        n = len(self.layout.words)
        if n == 0 or not np.isfinite(values).all():
            return {"raw": None, "score": None}
        magnitude = np.abs(values)
        total = float(magnitude.sum())
        if total <= 0:
            return {"raw": None, "score": None}
        p = magnitude / total
        p = p[p > 0]
        entropy = float(-(p * np.log(p)).sum())
        score = 1.0 if n <= 1 else 1.0 - entropy / math.log(n)
        return self._metric(entropy, lambda _raw: score)

    def faithfulness(self, word_attributions, target, directionality="signed"):
        values = np.asarray(word_attributions, dtype=np.float64).reshape(-1)
        if not len(values):
            return {"raw": None, "score": None}
        relevance = values if directionality == "signed" else np.abs(values)
        candidates = np.flatnonzero(relevance > 0) if directionality == "signed" else np.arange(len(values))
        if not len(candidates):
            return self._metric(0.0, lambda x: (x + 1.0) / 2.0)
        order = candidates[np.argsort(-relevance[candidates], kind="stable")]
        base = self._prob(self.input_ids, target)
        drops = []
        for fraction in (0.05, 0.10, 0.20, 0.50):
            count = max(1, int(math.ceil(len(self.layout.words) * fraction)))
            ids = self._delete_words(order[:min(count, len(order))])
            if ids is None:
                return {"raw": None, "score": None}
            change = base - self._prob(ids, target)
            drops.append(change if directionality == "signed" else abs(change))
        return self._metric(float(np.mean(drops)), lambda x: (x + 1.0) / 2.0)

    def correctness(self, word_attributions, target, directionality="signed"):
        values = np.asarray(word_attributions, dtype=np.float64).reshape(-1)
        if len(values) < 2:
            return {"raw": None, "score": None}
        base = self._prob(self.input_ids, target)
        changes = []
        for word_index in range(len(values)):
            ids = self._delete_words([word_index])
            if ids is None:
                return {"raw": None, "score": None}
            change = base - self._prob(ids, target)
            changes.append(change if directionality == "signed" else abs(change))
        relevance = values if directionality == "signed" else np.abs(values)
        if np.ptp(relevance) <= 0 or np.ptp(changes) <= 0:
            return {"raw": None, "score": None}
        tau = float(kendalltau(relevance, changes, variant="b").statistic)
        return self._metric(tau, lambda x: (x + 1.0) / 2.0)

    def robustness(self, word_attributions, target, explain_variant: Callable):
        base_values = np.asarray(word_attributions, dtype=np.float64).reshape(-1)
        if len(base_values) < 2 or not self.text:
            return {"raw": None, "score": None}
        eligible = [m for m in re.finditer(r"[A-Za-z]{3,}", self.text)]
        if not eligible:
            return {"raw": None, "score": None}
        token_ids = self.input_ids[0].detach().cpu().tolist()
        original_word_ids = [
            [token_ids[i] for i in positions] for positions in self.layout.word_positions
        ]
        correlations = []
        for variant_number in range(min(3, len(eligible))):
            chars = list(self.text)
            for word_index, match in enumerate(eligible):
                # Change an interior character with an alternating case pattern.
                position = match.start() + 1 + (variant_number % max(1, len(match.group()) - 2))
                char = chars[position]
                chars[position] = char.upper() if char.islower() else char.lower()
            variant_text = "".join(chars)
            try:
                try:
                    encoded = self.tokenizer(variant_text, return_tensors="pt", truncation=True,
                                             max_length=self.input_ids.shape[1], padding=True,
                                             return_offsets_mapping=True, return_special_tokens_mask=True)
                    offsets = encoded.pop("offset_mapping")[0].tolist()
                except (NotImplementedError, TypeError, ValueError):
                    encoded = self.tokenizer(variant_text, return_tensors="pt", truncation=True,
                                             max_length=self.input_ids.shape[1], padding=True,
                                             return_special_tokens_mask=True)
                    offsets = None
                ids = encoded["input_ids"]
                specials = encoded.pop("special_tokens_mask")[0].tolist()
                if ids.shape[1] != self.input_ids.shape[1]:
                    continue
                changed_layout = make_word_layout(
                    variant_text, ids[0], self.tokenizer.convert_ids_to_tokens(ids[0]), self.tokenizer,
                    offsets=offsets, special_tokens_mask=specials,
                )
                if len(changed_layout.words) != len(self.layout.words):
                    continue
                if changed_layout.word_positions != self.layout.word_positions:
                    continue
                changed_ids = ids[0].tolist()
                changed_word_ids = [[changed_ids[i] for i in positions]
                                    for positions in changed_layout.word_positions]
                changed_words = [i for i, (before, after) in enumerate(zip(original_word_ids, changed_word_ids))
                                 if before != after]
                if len(changed_words) < 2:
                    continue
                if int(self._logits(ids).argmax(dim=-1)[0]) != int(target):
                    continue
                variant_scores = explain_variant(ids.to(self.input_ids.device), changed_layout)
                variant_scores = np.asarray(variant_scores, dtype=np.float64).reshape(-1)
                if len(variant_scores) != len(base_values):
                    continue
                rho = float(spearmanr(base_values[changed_words], variant_scores[changed_words]).statistic)
                if math.isfinite(rho):
                    correlations.append(rho)
            except Exception:
                continue
        if not correlations:
            return {"raw": None, "score": None}
        return self._metric(float(np.mean(correlations)), lambda x: (x + 1.0) / 2.0)

    def _logits(self, ids):
        device = next(self.prediction_model.parameters()).device
        pad = self.tokenizer.pad_token_id
        ids = ids.to(device)
        mask = torch.ones_like(ids) if pad is None else (ids != pad).long()
        with torch.no_grad():
            output = self.prediction_model(input_ids=ids, attention_mask=mask)
        return output.logits if hasattr(output, "logits") else output[0]
