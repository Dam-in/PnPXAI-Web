"""Token-level Compactness and Robustness for text explainers."""

import numpy as np
import torch

from backend.core.pnpxai_adapter import normalize_attribution


class TextTokenMetrics:
    def __init__(self, input_ids, tokenizer):
        self.input_ids = input_ids
        special_ids = set(tokenizer.all_special_ids)
        self.positions = np.array(
            [i for i, token_id in enumerate(input_ids[0].tolist()) if token_id not in special_ids],
            dtype=np.intp,
        )
        self.mask_id = next(
            (token_id for token_id in (tokenizer.mask_token_id, tokenizer.unk_token_id, tokenizer.pad_token_id)
             if token_id is not None),
            None,
        )

    def _token_distribution(self, attribution):
        scores = normalize_attribution(attribution.detach().to(torch.float64), task="text").reshape(-1)
        if scores.size != self.input_ids.shape[1] or not np.isfinite(scores).all() or not self.positions.size:
            return None
        scores = scores[self.positions]
        mass = np.abs(scores).sum()
        return scores / mass if mass else scores

    def complexity(self, attribution):
        scores = self._token_distribution(attribution)
        if scores is None:
            return None
        mass = np.abs(scores)
        nonzero = mass[mass > 0]
        if not nonzero.size:
            return None
        return float(-np.dot(nonzero, np.log(nonzero)) / np.log(mass.size)) if mass.size > 1 else 0.0

    def sensitivity(self, explainer, model, inputs, targets, attribution):
        baseline = self._token_distribution(attribution)
        if baseline is None or self.mask_id is None:
            return None

        # Use the same deterministic single-token substitutions for every explainer.
        sample_indices = np.linspace(0, self.positions.size - 1, min(8, self.positions.size), dtype=int)
        distances = []
        for position in self.positions[sample_indices]:
            ids = self.input_ids.clone()
            ids[0, int(position)] = self.mask_id
            if inputs.is_floating_point():
                with torch.no_grad():
                    perturbed = model.embedding_layer(ids).detach()
                perturbed.requires_grad_(True)
            else:
                perturbed = ids
            scores = self._token_distribution(explainer.attribute(perturbed, targets))
            if scores is None:
                return None
            # Half the L1 distance between signed unit-mass vectors is in [0, 1].
            distances.append(float(np.abs(baseline - scores).sum() / 2))
        return max(distances)
