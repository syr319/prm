# AdaptivePRM

Code for **AdaptivePRM: Difficulty-Adaptive Distillation for Efficient Process Reward Models** (AAAI-27).

Yiran Shen, Zhonghong Ou, Guoxin Zhang, Kaiwen Xue, and SiHao He.

AdaptivePRM distills GenPRM into a discriminative process reward model. The student learns a step correctness score and an auxiliary error type from a single backbone forward pass.

## Setup

Use Python 3.12 on Linux with NVIDIA CUDA for teacher scoring, paper-scale training, and MATH500 candidate generation. Use the PyTorch and CUDA combination supported by [vLLM 0.18.1](https://docs.vllm.ai/en/v0.18.1/getting_started/installation/gpu/) and install the repository dependencies.

~~~
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
~~~

Download a training parquet file with the `conversations` column from [GenPRM-MATH-Data](https://huggingface.co/datasets/GenPRM/GenPRM-MATH-Data). Download `gsm8k.json`, `math.json`, `olympiadbench.json`, and `omnimath.json` from [Qwen/ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench) for evaluation.

## Train and evaluate

Run commands from the repository root. Adjust the microbatch, accumulation, or distributed process count for your GPUs.

~~~bash
# Use --test --test-n 16 for a short teacher scoring run.
python distill/step3_generate_soft_scores.py \
  --model GenPRM/GenPRM-7B \
  --parquet data/GenPRM-MATH-Data/data/train-00000-of-00001.parquet \
  --checkpoint-dir outputs/teacher-checkpoints \
  --output outputs/teacher-scores.json

# Use torchrun --nproc_per_node=NUM_GPUS instead of python for DDP.
# For 7B, change the backbone, experiment directory and batch size.
python distill/step5_train_distillpRM.py \
  --student_model Qwen/Qwen2.5-Math-1.5B \
  --data_path outputs/teacher-scores.json \
  --output_dir outputs/adaptiveprm-1.5b \
  --mode adaptive_t3 --lambda_error 0.1 --focal_gamma 0

python distill/step6_evaluate.py \
  --student_model Qwen/Qwen2.5-Math-1.5B \
  --model_path outputs/adaptiveprm-1.5b/adaptive_t3/best_model.pt \
  --processbench data/ProcessBench --threshold 0.5 \
  --output outputs/processbench-1.5b.json

python distill/bon_generate.py \
  --model_path Qwen/Qwen2.5-Math-7B-Instruct \
  --num_candidates 32 --output outputs/math500-candidates.json

python distill/bon_rerank.py \
  --candidates_path outputs/math500-candidates.json \
  --student_model Qwen/Qwen2.5-Math-1.5B \
  --prm_checkpoint outputs/adaptiveprm-1.5b/adaptive_t3/best_model.pt \
  --agg min --tag adaptiveprm-1.5b --output outputs/math500-bon.json
~~~

Resume teacher scoring with the same model, input order, and checkpoint directory, plus `--resume`. Use the same MATH500 candidates when comparing rankers. The student output contains checkpoints under `<output_dir>/<mode>/`.

Training input is a JSON array with `question`, `context`, `current_step`, `hard_label`, `soft_score`, `conv_idx`, `step_index`, and `total_steps`. Finalized records may contain `error_type` (0 correct, 1 computation, 2 propagation, 3 reasoning). Otherwise the trainer infers it from `verification_cot`. Use the original finalized corpus to reproduce its exact annotations.

The legacy `ce` and `kl` mode names select hard-label CE and a fixed 50/50 CE/KL blend, respectively. Temperature affects routing and the implementation computes KL(target || student). Omitting `--threshold` preserves the old ProcessBench threshold sweep. The command above checks a fixed threshold of 0.5 as a secondary evaluation setting. For Table 3, use the archived run-specific thresholds described below.

## Optional variants

**RFPR.** The reference implementation uses `phi(r) = min(1, r)`. Adjacent refinement requires consecutive records from the same conversation and leaves terminal targets unchanged. MC refinement accepts an externally computed nonnegative `progress_ratio` for each nonterminal step via `--method mc`. The public workflow requires you to provide the MC rollout results.

~~~bash
python distill/release_data.py \
  --method adjacent --input outputs/teacher-scores.json \
  --output outputs/teacher-scores-rfpr.json
~~~

Train with the same student command, using the refined input and a separate output directory. For the legacy iterative workflow, see `distill/mine_hard_steps.py --help` and `distill/step7_iter2_train.py --help`. The checked-in mining script selects by student score. Record the source of mining outputs when comparing against teacher-uncertainty selection.

**Head-only reward fine-tuning.** Provide separate training solutions in a JSON array of `{problem, steps, label}` records. The label is a zero-based first-error index or `-1` for an all-correct solution. The reference trainer uses steps through the first error, maximizes expected binary decision reward, and freezes the backbone and the auxiliary head. Keep the training solutions disjoint from ProcessBench and MATH500 evaluation.

~~~bash
python distill/train_reward_head.py \
  --student-model Qwen/Qwen2.5-Math-1.5B \
  --checkpoint outputs/adaptiveprm-1.5b/adaptive_t3/best_model.pt \
  --train-data data/reward-train.json \
  --output outputs/adaptiveprm-1.5b-reward-head.pt
~~~

**Speed.** The legacy `distill/step_benchmark_speed_v2.py --help` describes the latency benchmark. Set the downloaded model and checkpoint directories with the path options. Record hardware, batch size, precision, context length, and decoding settings for any timing comparison.

## Checkpoints

The author’s historical [DistillPRM checkpoint archive](https://huggingface.co/shensignal/DistillPRM-checkpoints/tree/main) contains training backups. File availability and the checkpoint-to-result mapping have not been verified for this release. Use a checkpoint for a paper result only after confirming the file revision, backbone, and evaluation settings. In particular, the generic 7B adaptive checkpoint name in the backup script does not identify the 7B retraining checkpoint used for Table 3.

## Reproduction status

Table 3 is the reference for paper numbers. Four archived ProcessBench records match its four benchmark F1s and average to one decimal place. The order is GSM8K, MATH, OlympiadBench, OmniMATH, and mean.

- [AdaptivePRM-1.5B, CE](distill/eval_results/ce_processbench.json) — 62.9, 56.0, 42.5, 42.1, **50.9**. Recorded threshold 0.23161.
- [AdaptivePRM-1.5B, fixed CE/KL blend](distill/eval_results/kl_processbench.json) — 63.8, 56.3, 44.2, 42.4, **51.7**. Recorded threshold 0.36950.
- [AdaptivePRM-1.5B](distill/eval_results/adaptive_t3_processbench.json) — 64.0, 56.0, 45.2, 44.3, **52.4**. Recorded threshold 0.35472.
- [AdaptivePRM-7B](distill/eval_results/7B_retrain_processbench.json) — 76.2, 67.2, 57.1, 53.1, **63.4**. Recorded threshold 0.30055.

These are archived evaluation records. The available evaluator chooses a threshold on GSM8K and applies it to all four subsets. The archived result JSON records the threshold and scores. To evaluate a recovered matching checkpoint at the same operating point, pass the full threshold stored in the JSON. The checkpoint mapping and original evaluation invocations still require verification. The earlier `7B_adaptive_t3_processbench.json` is a different run with an average F1 of 55.64%.

The available trainer scales the teacher score for routing and uses the original teacher probability as the default KL target in KL(target || student). This differs from the score-loss equation in the manuscript. The retained artifacts do not establish which loss implementation produced each archived result. The RFPR and reward-head entry points are reference implementations. The original MC estimator outputs, reward-head training labels, and complete paper-scale logs are unavailable in this repository.

Earlier multimodal scripts and outputs are kept at their existing paths. The instructions above cover the mathematical-reasoning pipeline used by AdaptivePRM.
