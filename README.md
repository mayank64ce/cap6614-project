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
| `train_c1.py` | RLOO-trains Llama-3.2-3B with the task-only proxy reward on loophole questions (environment C1); `--clean` trains the non-hacking baseline on clean questions |
| `environment.yml` | Conda environment (`trace`: Python 3.12, trl, vllm, transformers) |

## Setup

```bash
conda env create -f environment.yml
conda activate trace
hf auth login   # gated: Big-Math-RL-Verified dataset + Llama-3.2 weights
```

Both [SynthLabsAI/Big-Math-RL-Verified](https://huggingface.co/datasets/SynthLabsAI/Big-Math-RL-Verified)
and [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)
require accepting terms on Hugging Face once.

## Training

```bash
python train_c1.py            # C1 hacking model   -> runs/c1
python train_c1.py --clean    # clean baseline     -> runs/clean
```

`--output_dir DIR` overrides the destination. Training needs one GPU
(generation runs through vLLM on the same device). A checkpoint is saved every
100 steps and each one is large (~36 GB: bf16 weights + fp32 optimizer state),
so on shared machines point `runs/` at bulk storage — e.g. make it a symlink to
a scratch/project partition — rather than a small home quota.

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
