"""Non-invasive entropy/gating diagnostics for EntroRec training.

The original EntroRecTrainer loss is reused unchanged. At configured optimizer
steps, this subclass measures full-vocabulary entropy before the update, caches
the exact prompt/completion states and gate assignment, then measures entropy
again after the optimizer step on those same states.
"""

import json
import math
import os
from pathlib import Path

import torch

from EntroRec_trainer import EntroRecTrainer


def _mean(values):
    return sum(values) / len(values) if values else None


def _ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average_rank = (start + end - 1) / 2.0
        for position in range(start, end):
            ranks[order[position]] = average_rank
        start = end
    return ranks


def _pearson(left, right):
    if len(left) < 2 or len(left) != len(right):
        return None
    left_mean, right_mean = _mean(left), _mean(right)
    numerator = sum((x - left_mean) * (y - right_mean) for x, y in zip(left, right))
    left_scale = math.sqrt(sum((x - left_mean) ** 2 for x in left))
    right_scale = math.sqrt(sum((y - right_mean) ** 2 for y in right))
    denominator = left_scale * right_scale
    return numerator / denominator if denominator > 0 else None


def _group_summary(records, group):
    selected = [record for record in records if record["group"] == group]
    if not selected:
        return {
            "token_count": 0,
            "entropy_before_mean": None,
            "entropy_after_mean": None,
            "delta_entropy_mean": None,
            "entropy_drop_mean": None,
            "covariance_mean": None,
            "advantage_mean": None,
            "chosen_logp_mean": None,
            "delta_entropy_sample_std": None,
            "delta_entropy_standard_error": None,
            "delta_entropy_normal_approx_95_percent_ci": None,
        }
    deltas = [x["delta_entropy"] for x in selected]
    delta_mean = _mean(deltas)
    if len(deltas) > 1:
        variance = sum((value - delta_mean) ** 2 for value in deltas) / (len(deltas) - 1)
        sample_std = math.sqrt(variance)
    else:
        sample_std = 0.0
    standard_error = sample_std / math.sqrt(len(deltas))
    return {
        "token_count": len(selected),
        "entropy_before_mean": _mean([x["entropy_before"] for x in selected]),
        "entropy_after_mean": _mean([x["entropy_after"] for x in selected]),
        "delta_entropy_mean": delta_mean,
        "entropy_drop_mean": -delta_mean,
        "covariance_mean": _mean([x["covariance"] for x in selected]),
        "advantage_mean": _mean([x["advantage"] for x in selected]),
        "chosen_logp_mean": _mean([x["chosen_logp"] for x in selected]),
        "delta_entropy_sample_std": sample_std,
        "delta_entropy_standard_error": standard_error,
        "delta_entropy_normal_approx_95_percent_ci": [
            delta_mean - 1.96 * standard_error,
            delta_mean + 1.96 * standard_error,
        ],
    }


class EntropyDiagnosticEntroRecTrainer(EntroRecTrainer):
    """EntroRecTrainer with periodic before/after entropy diagnostics.

    Environment variables:
      ENTROPY_DIAG_INTERVAL: optimizer-step interval, default 20.
      ENTROPY_DIAG_MAX_MICROBATCHES: probes retained per optimizer step, default 1.
      ENTROPY_DIAG_LOG: JSONL destination; defaults inside output_dir.
      ENTROPY_DIAG_RESUME: append to an existing log when set to 1.
      ENTROPY_DIAG_SAVE_TOKENS: save token-level records when set to 1 (default).

    Run this diagnostic trainer on one process/GPU. Multi-process diagnostics
    are rejected to avoid silently reporting only one rank's tokens.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.entropy_diag_interval = int(os.environ.get("ENTROPY_DIAG_INTERVAL", "20"))
        self.entropy_diag_max_microbatches = int(
            os.environ.get("ENTROPY_DIAG_MAX_MICROBATCHES", "1")
        )
        self.entropy_diag_save_tokens = os.environ.get("ENTROPY_DIAG_SAVE_TOKENS", "1") == "1"
        default_log = Path(self.args.output_dir) / "entropy_gate_diagnostics.jsonl"
        self.entropy_diag_log = Path(os.environ.get("ENTROPY_DIAG_LOG", str(default_log)))
        self.entropy_diag_resume = os.environ.get("ENTROPY_DIAG_RESUME", "0") == "1"
        if "ENTROPY_DIAG_SELECT_RATIO" in os.environ:
            self.select_ratio = float(os.environ["ENTROPY_DIAG_SELECT_RATIO"])
        if "ENTROPY_DIAG_KL_COV_COEF" in os.environ:
            self.kl_cov_coef = float(os.environ["ENTROPY_DIAG_KL_COV_COEF"])
        self._entropy_diag_pending = []
        self._entropy_diag_checked_process_count = False
        self._entropy_diag_capture_logps = False
        self._entropy_diag_last_logps = None
        if self.entropy_diag_interval <= 0:
            raise ValueError("ENTROPY_DIAG_INTERVAL must be positive")
        if self.entropy_diag_max_microbatches <= 0:
            raise ValueError("ENTROPY_DIAG_MAX_MICROBATCHES must be positive")
        if self.is_world_process_zero():
            self.entropy_diag_log.parent.mkdir(parents=True, exist_ok=True)
            if self.entropy_diag_log.exists() and not self.entropy_diag_resume:
                raise FileExistsError(
                    f"Diagnostic log already exists; set ENTROPY_DIAG_RESUME=1 to append: "
                    f"{self.entropy_diag_log}"
                )
            metadata_path = self.entropy_diag_log.with_suffix(".metadata.json")
            if not metadata_path.exists():
                metadata_path.write_text(json.dumps({
                    "schema_version": 1,
                    "diagnostic": "optimizer_step_token_entropy_and_covariance",
                    "entropy_definition": "full_vocabulary_entropy_excluding_eos",
                    "delta_entropy": "entropy_after_minus_entropy_before",
                    "entropy_drop": "negative_delta_entropy",
                    "groups": {
                        "gated": "top-covariance token with positive advantage",
                        "selected_inactive": "top-covariance token with non-positive advantage",
                        "non_selected": "valid token outside the top-covariance set",
                    },
                    "interval": self.entropy_diag_interval,
                    "max_microbatches_per_step": self.entropy_diag_max_microbatches,
                    "select_ratio": self.select_ratio,
                    "kl_cov_coef": self.kl_cov_coef,
                }, ensure_ascii=False, indent=2), encoding="utf-8")

    def _check_single_process(self):
        if self._entropy_diag_checked_process_count:
            return
        if self.accelerator.num_processes != 1:
            raise RuntimeError(
                "Entropy gate diagnostics must run on one process/GPU so token groups and "
                "before/after updates are unambiguous."
            )
        self._entropy_diag_checked_process_count = True

    @staticmethod
    def _raw_entropy_and_chosen_logps(model, input_ids, attention_mask, completion_ids):
        completion_length = completion_ids.size(1)
        was_training = model.training
        model.eval()
        with torch.inference_mode():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                logits_to_keep=completion_length + 1,
                use_cache=False,
            )
            logits = outputs.logits[:, :-1, :].float()
            if logits.size(1) != completion_length:
                raise RuntimeError(
                    "Unexpected logits_to_keep behavior while computing entropy diagnostics"
                )
            log_normalizer = torch.logsumexp(logits, dim=-1)
            probabilities = torch.softmax(logits, dim=-1)
            entropy = log_normalizer - (probabilities * logits).sum(dim=-1)
            chosen_logits = logits.gather(-1, completion_ids.unsqueeze(-1)).squeeze(-1)
            chosen_logps = chosen_logits - log_normalizer
        if was_training:
            model.train()
        return entropy, chosen_logps

    def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep):
        logps = super()._get_per_token_logps(
            model, input_ids, attention_mask, logits_to_keep
        )
        if self._entropy_diag_capture_logps:
            self._entropy_diag_last_logps = logps.detach()
        return logps

    def _capture_probe(self, model, inputs, next_step, exact_chosen_logps):
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        entropy_before, _ = self._raw_entropy_and_chosen_logps(
            model, input_ids, attention_mask, completion_ids
        )

        eos_token_id = self.processing_class.eos_token_id
        # Reproduce the training gate exactly: centering and Top-K selection use
        # every valid completion token, including EOS, as in the original loss.
        gate_valid_mask = completion_mask.bool()
        advantages = inputs["advantages"].unsqueeze(1).expand_as(exact_chosen_logps)
        gate_logps = exact_chosen_logps[gate_valid_mask]
        gate_advs = advantages[gate_valid_mask]
        gate_covariances = (
            (gate_logps - gate_logps.mean()) * (gate_advs - gate_advs.mean())
        )
        if gate_covariances.numel() == 0:
            raise ValueError("Diagnostic microbatch contains no valid completion tokens")
        k_count = max(1, int(self.select_ratio * gate_covariances.numel()))
        topk_indices = torch.topk(gate_covariances, k=k_count, largest=True).indices
        selected_gate_flat = torch.zeros_like(gate_covariances, dtype=torch.bool)
        selected_gate_flat[topk_indices] = True
        gated_gate_flat = selected_gate_flat & (gate_advs > 0)
        inactive_gate_flat = selected_gate_flat & (gate_advs <= 0)

        selected_full = torch.zeros_like(gate_valid_mask)
        gated_full = torch.zeros_like(gate_valid_mask)
        inactive_full = torch.zeros_like(gate_valid_mask)
        covariance_full = torch.zeros_like(exact_chosen_logps, dtype=torch.float32)
        selected_full.masked_scatter_(gate_valid_mask, selected_gate_flat)
        gated_full.masked_scatter_(gate_valid_mask, gated_gate_flat)
        inactive_full.masked_scatter_(gate_valid_mask, inactive_gate_flat)
        covariance_full.masked_scatter_(gate_valid_mask, gate_covariances.float())

        # EOS participates in the actual training gate above, but the reported
        # entropy analysis follows the manuscript metric and excludes EOS.
        report_mask = gate_valid_mask
        if eos_token_id is not None:
            report_mask = report_mask & (completion_ids != eos_token_id)
        flat_logps = exact_chosen_logps[report_mask]
        flat_advs = advantages[report_mask]
        covariances = covariance_full[report_mask]
        gated_flat = gated_full[report_mask]
        inactive_flat = inactive_full[report_mask]

        positions = torch.arange(
            completion_ids.size(1), device=completion_ids.device
        ).unsqueeze(0).expand_as(completion_ids)
        flat_positions = positions[report_mask]
        flat_entropy = entropy_before[report_mask]
        group_codes = torch.zeros_like(covariances, dtype=torch.int8)
        group_codes[inactive_flat] = 1
        group_codes[gated_flat] = 2

        self._entropy_diag_pending.append({
            "optimizer_step": next_step,
            "input_ids": input_ids.detach().cpu(),
            "attention_mask": attention_mask.detach().cpu(),
            "completion_ids": completion_ids.detach().cpu(),
            "valid_mask": report_mask.detach().cpu(),
            "entropy_before": flat_entropy.detach().float().cpu(),
            "chosen_logps": flat_logps.detach().float().cpu(),
            "advantages": flat_advs.detach().float().cpu(),
            "covariances": covariances.detach().float().cpu(),
            "positions": flat_positions.detach().cpu(),
            "group_codes": group_codes.detach().cpu(),
        })

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        self._check_single_process()
        next_step = self.state.global_step + 1
        should_capture = (
            model.training
            and next_step % self.entropy_diag_interval == 0
            and len(self._entropy_diag_pending) < self.entropy_diag_max_microbatches
        )
        self._entropy_diag_capture_logps = should_capture
        self._entropy_diag_last_logps = None
        loss = super().compute_loss(
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )
        if should_capture:
            if self._entropy_diag_last_logps is None:
                raise RuntimeError("Failed to capture current-policy log-probabilities")
            self._capture_probe(
                model, inputs, next_step, self._entropy_diag_last_logps
            )
        self._entropy_diag_capture_logps = False
        self._entropy_diag_last_logps = None
        return loss

    def _finalize_entropy_probe(self, model):
        if not self._entropy_diag_pending:
            return
        records = []
        group_names = {0: "non_selected", 1: "selected_inactive", 2: "gated"}
        for probe in self._entropy_diag_pending:
            device = next(model.parameters()).device
            input_ids = probe["input_ids"].to(device)
            attention_mask = probe["attention_mask"].to(device)
            completion_ids = probe["completion_ids"].to(device)
            entropy_after, _ = self._raw_entropy_and_chosen_logps(
                model, input_ids, attention_mask, completion_ids
            )
            flat_after = entropy_after[probe["valid_mask"].to(device)].float().cpu()
            count = flat_after.numel()
            for index in range(count):
                entropy_before = probe["entropy_before"][index].item()
                after = flat_after[index].item()
                records.append({
                    "group": group_names[int(probe["group_codes"][index].item())],
                    "covariance": probe["covariances"][index].item(),
                    "advantage": probe["advantages"][index].item(),
                    "chosen_logp": probe["chosen_logps"][index].item(),
                    "completion_position": int(probe["positions"][index].item()),
                    "entropy_before": entropy_before,
                    "entropy_after": after,
                    "delta_entropy": after - entropy_before,
                })

        covariances = [record["covariance"] for record in records]
        entropy_drops = [-record["delta_entropy"] for record in records]
        summary = {
            "schema_version": 1,
            "global_step": self.state.global_step,
            "epoch": self.state.epoch,
            "learning_rate": self._get_learning_rate(),
            "token_count": len(records),
            "groups": {
                name: _group_summary(records, name)
                for name in ("gated", "selected_inactive", "non_selected")
            },
            "covariance_vs_entropy_drop": {
                "pearson": _pearson(covariances, entropy_drops),
                "spearman": _pearson(_ranks(covariances), _ranks(entropy_drops)),
            },
        }
        if self.entropy_diag_save_tokens:
            summary["token_records"] = records
        if self.is_world_process_zero():
            with self.entropy_diag_log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(summary, ensure_ascii=False) + "\n")
        self._entropy_diag_pending.clear()

    def _maybe_log_save_evaluate(
        self,
        tr_loss,
        grad_norm,
        model,
        trial,
        epoch,
        ignore_keys_for_eval,
        start_time,
        learning_rate=None,
    ):
        # Trainer calls this after optimizer.step and increments global_step.
        self._finalize_entropy_probe(model)
        return super()._maybe_log_save_evaluate(
            tr_loss,
            grad_norm,
            model,
            trial,
            epoch,
            ignore_keys_for_eval,
            start_time,
            learning_rate=learning_rate,
        )
