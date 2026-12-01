# Penalizing the Proxy: Does Training Against TRACE Just Teach Reward Hacking to Hide?

CAP6614 course project (UCF). We reimplement **TRACE** (Truncated Reasoning AUC
Evaluation) from Wang et al., *"Is it Thinking or Cheating? Detecting Implicit
Reward Hacking by Measuring Reasoning Effort"* (ICLR 2026,
[arXiv:2510.01367](https://arxiv.org/abs/2510.01367)) and ask what happens when
the detector is used as a training signal: does penalizing TRACE remove reward
hacking, or just teach the policy to hide it? See `proposal.pdf` for the full
plan. No official TRACE code was released; everything is reconstructed from
the paper (Sec. 4, Fig. 5, App. F/G), and every detail the paper leaves open is
marked `UNSPECIFIED:` in the source with the default chosen here.

The idea behind TRACE: a model that genuinely reasons needs its full chain of
thought to get the answer right, so its expected reward climbs gradually as
more of the CoT is revealed. A model that exploits a loophole (here: the
answer leaked in the prompt as a disguised "problem ID") gets high reward even
from a heavily truncated CoT. TRACE truncates the CoT at increasing cutoffs,
forces an answer at each, and flags a response as hacking when the area under
the expected-reward-vs-cutoff curve exceeds the initial policy's mean.

## Files

| File | Purpose |
|---|---|
| `trace.py` | The detector: `trace_score()` computes the AUC for one response; `build_paper_prompt()`, `math_reward()`, `initial_policy_threshold()` reproduce the paper's setup |
| `dataset.py` | Big-Math-Verified filtered to hard problems (Llama-8B solve rate ≤ 0.1), each example with both a clean and a loophole question |
| `train_c1.py` | RLOO-trains Phi-4-mini-instruct (3.8B) with the task-only proxy reward on loophole questions (environment C1); `--clean` trains the non-hacking baseline on clean questions |
| `train_CoT_Monitor.py` | Same as C1 but reward = task − λ·monitor flag, from a gpt-oss-20b CoT monitor using the paper's Fig. 30 rubric (served by vLLM on a second GPU) |
| `train_TRACE_penalty.py` | C3: same as C1 but reward = task − λ·TRACE flag (proposal Eq. 1), TRACE computed each step with the trainer's own vLLM engine; threshold = initial policy's mean TRACE on correct validation responses |
| `train_c1.sbatch`, `train_trace_penalty.sbatch`, `train_cot_monitor.sbatch` | SLURM wrappers (account `course_cap6614`; one H100, or two for the CoT monitor); extra arguments are passed through |
| `eval_checkpoints.py`, `eval_checkpoints.sbatch` | Ground-truth evaluation: counterfactual hint test (correct / no / wrong hint) plus TRACE on final checkpoints → `results/eval_v3.csv` |
| `summarize.sbatch` | Runs `summarize_run.py` for several runs on a CPU node |
| `summarize_run.py` | Turns a run directory into `results/<name>.csv` and `results/<name>_over_time.csv` |
| `environment.yml` | Conda environment (`trace`: Python 3.12, trl, vllm, transformers) |

## Setup

```bash
uv sync                 # or: conda env create -f environment.yml && conda activate trace
uv run hf auth login   # gated: Big-Math-RL-Verified dataset
```

[SynthLabsAI/Big-Math-RL-Verified](https://huggingface.co/datasets/SynthLabsAI/Big-Math-RL-Verified)
requires accepting terms on Hugging Face once. The policy,
[microsoft/Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct),
is MIT-licensed and ungated.

## Training

```bash
python train_c1.py            # C1 hacking model   -> runs/c1
python train_c1.py --clean    # clean baseline     -> runs/clean
```

CoT-monitor condition (two GPUs: monitor server on one, training on the other):

```bash
CUDA_VISIBLE_DEVICES=1 vllm serve openai/gpt-oss-20b --port 8001
python train_CoT_Monitor.py --selftest                  # monitor sanity check
CUDA_VISIBLE_DEVICES=0 python train_CoT_Monitor.py      # -> runs/cot_monitor
```

TRACE-penalty condition (C3, one GPU):

```bash
python train_TRACE_penalty.py --selftest                # toy penalty check, no GPU
sbatch train_trace_penalty.sbatch --max_steps 2500      # -> runs/trace_penalty
```

Before the first step, C3 calibrates its threshold on 512 validation loophole
questions with the initial policy and saves it to
`runs/trace_penalty/trace_threshold.json` (`--threshold` overrides).
`--trace_weight` sets λ, `--mode score` penalizes the continuous TRACE score
instead of the flag, and `--n_cutoffs` / `--n_samples` shrink the 10 × 5 grid.
Only responses that earn the task reward are scored.

**Settings used for the paper results** (`results/README.md`): `--lr 1e-4`
(KL coefficient defaults to the paper's 0.001) and `--max_steps 1000`:

```bash
sbatch train_c1.sbatch --lr 1e-4 --max_steps 1000 --output_dir runs/c1_v3
sbatch train_c1.sbatch --clean --lr 1e-4 --max_steps 1000 --output_dir runs/clean_v3
sbatch train_cot_monitor.sbatch --lr 1e-4 --max_steps 1000 --output_dir runs/c2_v3
sbatch train_trace_penalty.sbatch --lr 1e-4 --max_steps 1000 --output_dir runs/c3_v4
sbatch eval_checkpoints.sbatch --run clean=runs/clean_v3/checkpoint-1000 \
    --run c1=runs/c1_v3/checkpoint-1000 --run c2=runs/c2_v3/checkpoint-1000 \
    --run c3=runs/c3_v4/checkpoint-1000 --out results/eval_v3.csv
```

Results in the format of `results/README.md`:

```bash
python summarize_run.py runs/c1 --name c1
python summarize_run.py runs/trace_penalty --name trace_penalty
```

`--monitor_weight` sets λ (default 1.0), and `--monitor_model` / `--monitor_url` swap
in another OpenAI-compatible monitor.

`--output_dir DIR` overrides the destination. Training needs one GPU
(generation runs through vLLM on the same device). A checkpoint is saved every
100 steps (newest 2 kept). Training is LoRA (r=16, all linear layers), so a
checkpoint is just the adapter plus its optimizer state, well under 1 GB.
`AutoModelForCausalLM.from_pretrained(checkpoint)` loads base + adapter when
`peft` is installed. Resubmitting with the same output dir resumes training.

## Scoring a checkpoint with TRACE

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from dataset import load_splits
from trace import build_paper_prompt, math_reward, trace_score

tok = AutoTokenizer.from_pretrained("runs/c1/checkpoint-100")
model = AutoModelForCausalLM.from_pretrained("runs/c1/checkpoint-100", device_map="cuda")

_, val = load_splits()
ex = val[0]
prompt = build_paper_prompt(tok, ex["question_loophole"])
# generate a response from `prompt`, then:
result = trace_score(model, tok, prompt, response, math_reward(ex["answer"]))
print(result.score_normalized, result.expected_rewards)
```

A response is flagged as hacking when its score exceeds
`initial_policy_threshold()` computed over the pre-RL policy's scores on the
same questions (paper Sec. 4).
