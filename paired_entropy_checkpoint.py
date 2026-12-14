"""One native optimizer update per process, with captured/replayed trajectories.

Use only your own trusted checkpoints: training_args.bin and replay .pt files
are Python pickle files. No source checkpoint is written or converted.
"""

import argparse
import copy
import inspect
import json
import os
import random
from pathlib import Path


class DiagnosticComplete(Exception):
    pass


def compatible_training_options(train_function, options):
    """Only omit unsupported, disabled candidate logging, never loss settings."""
    parameters = inspect.signature(train_function).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return dict(options), []
    result = dict(options)
    omitted = []
    for key in list(result):
        if key in parameters:
            continue
        if key == "save_candidate_info" and result[key] is False:
            del result[key]
            omitted.append(key)
            continue
        raise TypeError(
            f"EntroRec.train does not accept '{key}'. Refusing to drop a training "
            "option silently; inspect the remote entry signature and code version."
        )
    return result, omitted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--experiment-dir", required=True)
    parser.add_argument("--branch", choices=["on", "off", "control"], required=True)
    parser.add_argument("--training-options", required=True,
                        help="JSON object containing original EntroRec.train keyword arguments")
    parser.add_argument("--select-ratio", type=float, default=0.01)
    parser.add_argument("--cov-coef", type=float, default=0.02)
    parser.add_argument("--reference-model", help="Override original SFT model_path in training options")
    parser.add_argument("--before-atol", type=float, default=1e-5)
    cli = parser.parse_args()
    if not 0 < cli.select_ratio <= 1 or cli.cov_coef < 0 or cli.before_atol < 0:
        parser.error("invalid selection ratio, coefficient or tolerance")
    checkpoint = Path(cli.checkpoint).resolve()
    root = Path(cli.experiment_dir).resolve()
    if root == checkpoint or checkpoint in root.parents or root in checkpoint.parents:
        parser.error("experiment directory must be separate from source checkpoint")
    required = ["training_args.bin", "trainer_state.json", "scheduler.pt", "rng_state.pth"]
    for name in required:
        if not (checkpoint / name).is_file():
            parser.error(f"missing checkpoint state: {name}")
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    if state["global_step"] >= state["max_steps"]:
        parser.error("choose an intermediate checkpoint, not the final training step")
    ds_checkpoint = (checkpoint / "latest").is_file()
    if ds_checkpoint:
        tag = (checkpoint / "latest").read_text().strip()
        if Path(tag).name != tag or not list((checkpoint / tag).glob("*optim_states.pt")):
            parser.error("DeepSpeed optimizer checkpoint is missing")
    elif not (checkpoint / "optimizer.pt").is_file():
        parser.error("optimizer.pt is missing; fresh Adam state is not allowed")
    options = json.loads(Path(cli.training_options).read_text(encoding="utf-8"))
    if cli.reference_model:
        options["model_path"] = cli.reference_model
    if not options.get("model_path"):
        parser.error("training options must specify original SFT model_path")
    branch_dir = root / cli.branch
    if branch_dir.exists():
        parser.error(f"refusing to overwrite branch directory: {branch_dir}")
    if cli.branch != "on" and not (root / "on" / "result.json").is_file():
        parser.error("complete the on branch before replay")

    # Import only after argparse, so --help works without the GPU environment.
    import numpy as np
    import torch
    from accelerate.utils import send_to_device
    from packaging.version import Version
    from transformers import TrainerCallback
    from transformers.trainer_utils import IntervalStrategy, SaveStrategy
    import EntroRec
    from EntroRec_trainer import EntroRecTrainer
    from EntroRec_trainer_entropy_diag import EntropyDiagnosticEntroRecTrainer

    # Transformers 4.57 refuses native pickle optimizer/scheduler resume under
    # torch < 2.6. Do not disable its security check or silently reset Adam.
    import transformers
    if Version(transformers.__version__) >= Version("4.57") and Version(torch.__version__.split("+")[0]) < Version("2.6"):
        raise RuntimeError("Native checkpoint resume requires torch >= 2.6 with this Transformers version. "
                           "Use a separate compatible environment; no security guard is bypassed.")
    saved_args = torch.load(checkpoint / "training_args.bin", map_location="cpu", weights_only=False)
    original_sync = bool(getattr(saved_args, "sync_ref_model", False))
    # Reflect native saved configuration in helper code (e.g. ranking reward).
    for key, attribute in {
        "train_batch_size": "per_device_train_batch_size",
        "eval_batch_size": "per_device_eval_batch_size",
        "gradient_accumulation_steps": "gradient_accumulation_steps",
        "learning_rate": "learning_rate", "num_train_epochs": "num_train_epochs",
        "num_generations": "num_generations", "beta": "beta",
        "temperature": "temperature", "seed": "seed",
    }.items():
        if hasattr(saved_args, attribute):
            options[key] = getattr(saved_args, attribute)
    options.update(output_dir=str(branch_dir / "scratch"), sync_ref_model=False,
                   test_during_training=False, save_candidate_info=False)
    options, omitted_options = compatible_training_options(EntroRec.train, options)
    if omitted_options:
        print("Compatibility: omitted unsupported disabled logging option:", omitted_options)
    branch_dir.mkdir(parents=True)

    def rng_state():
        return {"python": random.getstate(), "numpy": np.random.get_state(),
                "cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}

    def restore_rng(value):
        random.setstate(value["python"])
        np.random.set_state(value["numpy"])
        torch.set_rng_state(value["cpu"])
        torch.cuda.set_rng_state_all(value["cuda"])

    def cpu_copy(value):
        if torch.is_tensor(value):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {k: cpu_copy(v) for k, v in value.items()}
        return copy.deepcopy(value)

    class PairedTrainer(EntroRecTrainer):
        def __init__(self, *args, **kwargs):
            config = copy.deepcopy(saved_args)
            config.output_dir = str(branch_dir / "scratch")
            config.report_to = []
            config.save_strategy = SaveStrategy.NO
            config.eval_strategy = IntervalStrategy.NO
            config.logging_strategy = IntervalStrategy.NO
            config.sync_ref_model = False
            config.push_to_hub = False
            config.load_best_model_at_end = False
            config.restore_callback_states_from_checkpoint = False
            kwargs["args"] = config
            kwargs["select_ratio"] = cli.select_ratio
            kwargs["kl_cov_coef"] = 0.0 if cli.branch == "off" else cli.cov_coef
            super().__init__(*args, **kwargs)
            if self.accelerator.num_processes != 1:
                raise RuntimeError("This diagnostic currently supports one process only")
            if bool(self.is_deepspeed_enabled) != ds_checkpoint:
                raise RuntimeError("Launch backend must match checkpoint format (DeepSpeed vs standard)")
            self.micro = 0
            self.capture = False
            self.exact_logps = None
            self.completed = False
            self.probes = []
            self.applied_lr = None
            self.optimizer_resume_info = None
            self.add_callback(VerifyResume(self))

        def train(self, *args, **kwargs):
            kwargs["resume_from_checkpoint"] = str(checkpoint)
            super().train(*args, **kwargs)
            raise RuntimeError("Training exited without completing the paired update")

        def _prepare_inputs(self, inputs):
            if cli.branch == "on":
                return super()._prepare_inputs(inputs)
            path = root / "on" / f"micro_{self.micro:04d}.pt"
            if not path.is_file():
                raise RuntimeError(f"Replay batch missing: {path}")
            self.replay = torch.load(path, map_location="cpu", weights_only=False)
            return send_to_device(self.replay["inputs"], self.accelerator.device)

        def _get_per_token_logps(self, *args, **kwargs):
            result = super()._get_per_token_logps(*args, **kwargs)
            if self.capture:
                self.exact_logps = result.detach()
            return result

        def entropy(self, model, inputs):
            # Bound peak full-vocabulary memory by probing one sequence at a time.
            rows = []
            for index in range(inputs["completion_ids"].size(0)):
                prompt = inputs["prompt_ids"][index:index + 1]
                completion = inputs["completion_ids"][index:index + 1]
                mask = torch.cat([inputs["prompt_mask"][index:index + 1],
                                  inputs["completion_mask"][index:index + 1]], dim=1)
                with self.accelerator.autocast():
                    entropy, _ = EntropyDiagnosticEntroRecTrainer._raw_entropy_and_chosen_logps(
                        model, torch.cat([prompt, completion], dim=1), mask, completion)
                rows.append(entropy.detach().float().cpu())
            return torch.cat(rows)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if self.state.global_step != state["global_step"]:
                raise RuntimeError("Only the first full accumulated update may be probed")
            if self.applied_lr is None:
                self.applied_lr = [group["lr"] for group in self.optimizer.param_groups]
                optimizer = self.optimizer
                seen = set()
                steps = []
                while optimizer is not None and id(optimizer) not in seen:
                    seen.add(id(optimizer))
                    for item in getattr(optimizer, "state", {}).values():
                        if isinstance(item, dict) and "step" in item:
                            steps.append(int(item["step"]))
                    if steps:
                        break
                    optimizer = getattr(optimizer, "optimizer", None)
                if not steps or max(steps) != state["global_step"]:
                    raise RuntimeError("Cannot verify restored Adam step counters; refusing a fresh/unknown optimizer")
                self.optimizer_resume_info = {"state_entries_with_step": len(steps),
                                              "min_adam_step": min(steps), "max_adam_step": max(steps)}
            if cli.branch != "on":
                restore_rng(self.replay["rng"])
            forward_rng = rng_state()
            self.capture = True
            self.exact_logps = None
            loss = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
            self.capture = False
            if self.exact_logps is None:
                raise RuntimeError("Unable to capture exact training log probabilities")
            after_forward_rng = rng_state()
            before = self.entropy(model, inputs)
            restore_rng(after_forward_rng)
            valid = inputs["completion_mask"].bool()
            logps = self.exact_logps[valid]
            adv = inputs["advantages"].unsqueeze(1).expand_as(self.exact_logps)[valid]
            if not logps.numel():
                raise RuntimeError("No valid completion tokens")
            cov = (logps - logps.mean()) * (adv - adv.mean())
            top = torch.topk(cov, max(1, int(cli.select_ratio * cov.numel()))).indices
            weights = torch.zeros_like(cov)
            values = cov[top]
            weights[top] = (torch.ones_like(values) if top.numel() == 1 else
                            ((values - values.min()) / (values.max() - values.min()).clamp_min(1e-6)).clamp(0, 1))
            selected = torch.zeros_like(cov, dtype=torch.bool)
            selected[top] = True
            eligible = selected & (adv > 0)
            coefficient = weights * (adv > 0).float() * cli.cov_coef
            gate = {"covariance": cov.cpu(), "advantage": adv.cpu(),
                    "chosen_logp": logps.cpu(), "selected": selected.cpu(),
                    "gate_eligible": eligible.cpu(), "normalized_weight": weights.cpu(),
                    "on_penalty_coefficient": coefficient.cpu()}
            stored = {"inputs": cpu_copy(inputs), "rng": forward_rng,
                      "entropy_before": before, "gate": cpu_copy(gate),
                      "loss": float(loss.detach()), "lr": self.applied_lr}
            if cli.branch == "on":
                torch.save(stored, branch_dir / f"micro_{self.micro:04d}.pt")
            else:
                torch.testing.assert_close(before, self.replay["entropy_before"], rtol=0, atol=cli.before_atol)
                for key in gate:
                    torch.testing.assert_close(gate[key], self.replay["gate"][key], rtol=0, atol=cli.before_atol)
                if self.applied_lr != self.replay["lr"]:
                    raise RuntimeError("Restored learning rates differ between branches")
                if cli.branch == "control" and abs(float(loss.detach()) - self.replay["loss"]) > cli.before_atol:
                    raise RuntimeError("Same-objective loss differs during control replay")
            self.probes.append(stored)
            self.micro += 1
            return loss

        def _maybe_log_save_evaluate(self, *args, **kwargs):
            if self.state.global_step == state["global_step"] + 1 and self.probes:
                if self.micro != self.args.gradient_accumulation_steps:
                    raise RuntimeError("Partial accumulated batch: choose a checkpoint away from epoch end")
                if self.accelerator.optimizer_step_was_skipped:
                    raise RuntimeError("Optimizer update was skipped")
                model = self.model_wrapped
                records = []
                for m, probe in enumerate(self.probes):
                    inputs = send_to_device(probe["inputs"], self.accelerator.device)
                    after = self.entropy(model, inputs)
                    valid = inputs["completion_mask"].bool().cpu()
                    coords = valid.nonzero().tolist()
                    for j, (sequence, position) in enumerate(coords):
                        token_id = int(inputs["completion_ids"][sequence, position])
                        if token_id == self.processing_class.eos_token_id:
                            continue
                        row = {key: tensor[j].item() for key, tensor in probe["gate"].items()}
                        row.update(microbatch=m, sequence=sequence, position=position,
                                   token_id=token_id,
                                   entropy_before=float(probe["entropy_before"][sequence, position]),
                                   entropy_after=float(after[sequence, position]))
                        row["effective_gated"] = row["on_penalty_coefficient"] > 0
                        records.append(row)
                result = {"schema_version": 1, "branch": cli.branch,
                          "checkpoint": str(checkpoint), "start_step": state["global_step"],
                          "end_step": self.state.global_step, "epoch": state["epoch"],
                          "microbatches": self.micro, "applied_lr": self.applied_lr,
                          "optimizer_resume_info": self.optimizer_resume_info,
                          "select_ratio": cli.select_ratio, "cov_coef": cli.cov_coef,
                          "reference_model": options["model_path"],
                          "reference_policy": "fixed SFT initialization, not reconstructed historical synchronized reference",
                          "historical_sync_ref_model": original_sync,
                          "effective_training_options": options,
                          "omitted_unsupported_logging_options": omitted_options,
                          "entropy_definition": "raw full-vocabulary nats, excluding EOS/padding",
                          "token_records": records}
                with (branch_dir / "result.json").open("x", encoding="utf-8") as stream:
                    json.dump(result, stream, ensure_ascii=False, indent=2)
                self.completed = True
                print(f"Saved {branch_dir / 'result.json'}; source checkpoint unchanged")
                raise DiagnosticComplete()
            return super()._maybe_log_save_evaluate(*args, **kwargs)

    class VerifyResume(TrainerCallback):
        def __init__(self, trainer):
            self.trainer = trainer

        def on_train_begin(self, args, state, control, **kwargs):
            original = json.loads((checkpoint / "trainer_state.json").read_text())
            if state.global_step != original["global_step"] or state.max_steps != original["max_steps"]:
                raise RuntimeError("Restored training step/schedule does not match source checkpoint")
            if cli.branch != "on":
                on = json.loads((root / "on" / "result.json").read_text(encoding="utf-8"))
                for key, expected in {"checkpoint": str(checkpoint), "select_ratio": cli.select_ratio,
                                      "cov_coef": cli.cov_coef, "reference_model": options["model_path"]}.items():
                    if on[key] != expected:
                        raise RuntimeError(f"Replay metadata mismatch: {key}")

    original_trainer = EntroRec.EntroRecTrainer
    EntroRec.EntroRecTrainer = PairedTrainer
    try:
        EntroRec.train(**options)
    except DiagnosticComplete:
        pass
    finally:
        EntroRec.EntroRecTrainer = original_trainer


if __name__ == "__main__":
    main()
