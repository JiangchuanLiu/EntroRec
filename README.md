# EntroRec: Mitigating the Popularity Concentration via Covariance-Gated Entropy Enhancement for Generative Recommendation

EntroRec generates the next item title from a user's interaction history. During reinforcement learning, it ranks token positions by their contribution to the covariance between log probability and advantage. Among the selected positions, it applies an additional KL penalty to positive-advantage trajectories and scales the penalty by the local covariance score.

This repository includes [training](#training), [recommendation and exposure evaluation](#recommendation-and-exposure-evaluation), and [token-level entropy analysis](#token-level-entropy-analysis).

## Setup

Run the examples from the repository root in Bash. Replace the `/path/to/...` placeholders with local model directories. The examples use a CUDA GPU with BF16 support.

```bash
git clone https://github.com/JiangchuanLiu/EntroRec.git
cd EntroRec
conda create -n entrorec python=3.10 -y
conda activate entrorec
```

Install a CUDA-compatible build of PyTorch for your system. For paired checkpoint updates with Transformers 4.57.6, use PyTorch 2.6 or later. The [environment snapshot](requirements.txt) contains machine-specific paths and an older PyTorch pin. To avoid those paths, install the project dependencies directly after installing PyTorch.

```bash
python -m pip install transformers==4.57.6 trl==0.24.0 accelerate==1.12.0 \
  datasets==4.5.0 deepspeed fire bitsandbytes wandb numpy pandas tqdm packaging
```

## Datasets

The [data directory](data/Amazon/) contains chronological splits in `train/`, `valid/`, and `test/`, title catalogs in `info/`, and training-derived head titles in `train/*_head_titles.json`. Each row pairs an interaction history with its next-item target.

| Dataset | Category | File stem |
| --- | --- | --- |
| Industrial | `Industrial_and_Scientific` | `Industrial_and_Scientific_5_1996-10-2018-11` |
| Toys | `Toys_and_Games` | `Toys_and_Games_5_2016-10-2018-11` |
| Yelp | `Yelp` | `Yelp_5_2021-1-2021-12` |

Set these variables once per shell. The examples use Industrial. To evaluate another dataset, change both `CATEGORY` and `STEM` and use the corresponding model.

```bash
CATEGORY=Industrial_and_Scientific
STEM=Industrial_and_Scientific_5_1996-10-2018-11
DATA=data/Amazon
TRAIN="$DATA/train/$STEM.csv"
VALID="$DATA/valid/$STEM.csv"
TEST="$DATA/test/$STEM.csv"
CATALOG="$DATA/info/$STEM.txt"
HEADS="$DATA/train/${CATEGORY}_head_titles.json"
OUT="diagnostics/$CATEGORY"
mkdir -p "$OUT"
```

## Training

### Supervised fine-tuning

For EntroRec-SFT, start with the Qwen2.5-1.5B backbone and fine-tune it on the recommendation task with [sft.py](sft.py). For EntroRec-Base, skip this step and use the backbone directly in the next section.

```bash
BASE_MODEL=/path/to/Qwen2.5-1.5B
WANDB_MODE=offline python sft.py --base_model "$BASE_MODEL" \
  --train_file "$TRAIN" --eval_file "$VALID" --category "$CATEGORY" \
  --output_dir "output/sft/$CATEGORY" --seed 42
```

### EntroRec training

[EntroRec.py](EntroRec.py) configures the training run. [EntroRec_trainer.py](EntroRec_trainer.py) implements the covariance gate and KL penalty. The example below uses the SFT checkpoint. To train from the backbone, set `INITIAL_MODEL` to its directory and choose a separate output directory.

```bash
INITIAL_MODEL="output/sft/$CATEGORY/final_checkpoint"
RUN_DIR="output/entrorec_sft/$CATEGORY"
accelerate launch --config_file config/zero2_opt.yaml --num_processes 1 \
  EntroRec.py --model_path "$INITIAL_MODEL" --category "$CATEGORY" \
  --train_file "$TRAIN" --eval_file "$VALID" --info_file "$CATALOG" \
  --train_batch_size 16 --gradient_accumulation_steps 32 --num_generations 16 \
  --num_train_epochs 2 --learning_rate 1e-5 --beta 0.001 --reward_type ranking \
  --beam_search True --add_gt False --sync_ref_model True \
  --test_during_training False --output_dir "$RUN_DIR"
```

Check `select_ratio` and `kl_cov_coef` in the trainer constructor call in `EntroRec.py` before training. The current entry point sets them directly. Its category mapping supports Industrial and Toys. For Yelp training, add `"Yelp": "restaurants"` to `category_dict` in `EntroRec.py`. The SFT and evaluation scripts already recognize Yelp.

## Recommendation and exposure evaluation

Use a local checkpoint containing the model and tokenizer. [LogitProcessor.py](LogitProcessor.py) restricts decoding to catalog titles. The following commands generate 20 candidates per test instance, keep valid titles in beam order, remove duplicates, and evaluate at 5 and 10.

```bash
MODEL=/path/to/EntroRec/checkpoint
RESULT="$OUT/beam_results.json"
python evaluate_revised.py --base-model "$MODEL" --category "$CATEGORY" \
  --test-data "$TEST" --info-file "$CATALOG" --mode beam \
  --num-candidates 20 --max-new-tokens 128 --seed 42 --output "$RESULT"

python calc_revised.py --path "$RESULT" --item-path "$CATALOG" \
  --head-titles-path "$HEADS" --top-k 5,10 --output "$OUT/ranking.json"

python calc_exposure_revised.py --path "$RESULT" --item-path "$CATALOG" \
  --head-titles-path "$HEADS" --top-k 5,10 --output-dir "$OUT"
```

- **Ranking** reports HR and NDCG on the full test set. Tail-HR and Tail-NDCG use the same subset of instances whose target belongs to the tail.
- **Exposure** reports catalog coverage, normalized exposure entropy, Gini, and the head-item share of exposure (MCD). The calculation includes catalog titles with zero exposure.

Both metric scripts read the same beam results. If fewer than 10 valid unique titles remain for any instance, rerun generation with a larger `--num-candidates` and a fresh output path. Use a separate output directory for each model.

## Token-level entropy analysis

### Checkpoint trajectories

[Evaluate checkpoint entropy](evaluate_checkpoint_token_entropy.py) measures the model's uncertainty over the full vocabulary at fixed ground-truth title prefixes, before decoding constraints. The primary metric is the token-weighted mean entropy in nats, excluding padding and positions whose target is EOS.

Point `MODEL_DIR` to a run directory containing numbered `checkpoint-*` subdirectories. Reuse the same test file and index file when comparing models. The legacy option `NUM_USERS` counts test instances, which can include multiple rows from one user.

```bash
MODEL_DIR=/path/to/EntroRec/model_run \
CATEGORY="$CATEGORY" TEST_DATA="$TEST" NUM_USERS=2000 SEED=42 \
INDICES_FILE="$OUT/indices_seed42_n2000.json" OUTPUT_DIR="$OUT" \
OUTPUT_JSON="$OUT/entrorec_token_entropy.json" \
bash evaluate_checkpoint_token_entropy.sh
```

The launcher runs [summarize_token_entropy.py](summarize_token_entropy.py) automatically. Use the `progress` and `token_entropy` columns in the summary CSV to plot each run's trajectory. Choose a new `OUTPUT_JSON` for each run.

### Paired updates and covariance gating

For the Industrial analysis, use the original SFT reference and an intermediate EntroRec checkpoint with saved optimizer, scheduler, trainer, and random-number states. The paired update runs on one process. Review [the training options](paired_entropy_training_options.json) and set `SELECT_RATIO` and `COV_COEF` to match the run being analyzed.

```bash
SFT_MODEL=/path/to/SFT/model
PAIR="$OUT/paired_step_XXX"
MODEL_PATH="$SFT_MODEL" CHECKPOINT=/path/to/EntroRec/checkpoint-XXX \
EXPERIMENT_DIR="$PAIR" SELECT_RATIO=0.01 COV_COEF=0.02 \
bash run_paired_entropy_checkpoint.sh
```

[The paired evaluator](paired_entropy_checkpoint.py) uses [token diagnostics](EntroRec_trainer_entropy_diag.py) to measure entropy before and after one optimizer update. ON applies the additional penalty. CONTROL repeats ON to check replay consistency. OFF disables only the additional penalty. All three branches use the same trajectories, advantages, and fixed SFT reference.

[The summarizer](summarize_paired_entropy.py) writes `paired_entropy_summary.json`. Keep the adjacent `on/micro_*.pt` files for gate comparisons. Repeat with a distinct experiment directory for each checkpoint.

```bash
python rq6_gate_comparison.py "$PAIR/paired_entropy_summary.json" \
  --output "$PAIR/gate_comparison.csv"
python rq6_head_tail.py "$PAIR/paired_entropy_summary.json" \
  --tokenizer "$SFT_MODEL" --catalog "$CATALOG" --heads "$HEADS" \
  --output "$PAIR/head_tail.csv"
```
