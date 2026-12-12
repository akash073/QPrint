# QPrint analysis code (ASIA CCS 2027 submission)

Reproduces every result in Sections 6.1, 6.3, 6.4 and 6.5 of the paper, and Figures 3 and 6-10,
from the two telemetry files. All attacks use leave-one-device-out evaluation: the test device is
never seen during training.

## Setup

    pip install -r requirements.txt

Put the two data files in `data/` (or point `QPRINT_DATA` at their folder):

| File | Contents |
|---|---|
| `data/merged_all_telemetry.csv` | Level 1: classical vs. hybrid vision models, 10 devices |
| `data/merged_all_csv_files_26_devices.xlsx` | Level 2: 20 VQC configurations, 26 devices |

Different file names: set `QPRINT_L1` and `QPRINT_L2`, e.g.
`QPRINT_L1=my_level1.csv python analysis/l1.py`.

## Scripts

Run from this folder, e.g. `python analysis/ablate.py`. Each writes a JSON file to `results/`.
Times are for a 2-core machine; a lab workstation is much faster.

| Script | What it computes | Paper | Time |
|---|---|---|---|
| `analysis/common.py` | Shared code: data loading, features, classifiers, LODO loop, metrics | - | - |
| `analysis/repro.py` | Level-2 full-feature attack (RF, Extra Trees, HGB), per-device spread | Sec. 5.5, 7 | ~6 min |
| `analysis/ablate.py` | Level-2 feature-set ablation (timing only ... all 11 features) | Fig. 7, Sec. 6.3 | ~10 min |
| `analysis/l1.py` | Level-1 ablation, quantum-class recall / FPR, per-dataset accuracy, dataset and model transfer | Sec. 6.1, Fig. 3, Fig. 7, Sec. 6.5 | ~4 min |
| `analysis/calib.py` | Gate count vs. timing correlation; matched-hardware attack | Sec. 6.3, 6.4 | ~3 min |
| `analysis/calib_robust.py` | Host-calibrated attack with three reference circuits, reference excluded from evaluation | Sec. 6.4 | ~3 min |
| `analysis/final_l2.py` | Calibrated attacker: top-3 accuracy, leaked bits, repeated observations, joint configuration | Table 7, Fig. 9 | ~3 min |
| `analysis/defenses.py` | Six simulated countermeasures vs. adaptive and non-adaptive attackers (Level 1 and calibrated Level 2) | Sec. 6.7, Table, Fig. | ~25 min |
| `analysis/run_llm_attacks.py` | One-command launcher: cheap OpenAI / Claude / Gemini models, all LLM configurations, summary table | New | 20-40 min |
| `analysis/llm_attacker.py` | LLM attacker, zero-shot or few-shot, via any OpenAI-compatible endpoint (vLLM, Ollama, OpenAI, ...). Needs a GPU or API; see below | New | 15-60 min per run |
| `analysis/figdata.py` | Memory drift per device, timing vs. gates, per-device accuracy for the three attackers | Fig. 6, 8, 10 | ~2 min |
| `figures/make_analysis_figures.py` | Draws Figures 3 and 6-10 from `results/` | Fig. 3, 6-10 | <1 min |
| `figures/make_defense_figure.py` | Countermeasure trade-off figure from `results/defenses.json` | Fig. (countermeasures) | <1 min |
| `figures/make_figures.py` | Draws Figures 4, 5 and the appendix figure from the values in the original figures | Fig. 4, 5, 11 | <1 min |
| `figures/qprint_overview.tex`, `figures/qprint_circuits.tex` | Figures 1 and 2 (TikZ; compile with pdflatex) | Fig. 1, 2 | - |

`run_all.sh` runs everything in order. `results/` already contains the outputs used in the paper,
so the figure scripts work without re-running the analysis.

## LLM attacker

### Quick start with cheap hosted models (about $1 for all three)

`analysis/run_llm_attacks.py` runs GPT-6 Luna, Claude Haiku 5.5 and Gemini 2.5 Flash-Lite. The three run in
parallel, and each one does all four configurations (zero-shot and few-shot, k = 1 and 10). Put the two data
files in `data/` first.

    pip install -r requirements.txt
    export OPENAI_API_KEY=sk-...          # set only the keys you have; missing providers are skipped
    export ANTHROPIC_API_KEY=sk-ant-...
    export GEMINI_API_KEY=...             # from aistudio.google.com

    python analysis/run_llm_attacks.py --check     # 1 tiny request each: keys and model names OK?
    python analysis/run_llm_attacks.py --test      # 25 prompts per model, ~1 min, a few cents
    python analysis/run_llm_attacks.py             # full run: ~440 prompts x 4 configs per model, ~20-40 min
    python analysis/run_llm_attacks.py --summary   # results/llm_results.md and .csv

- Run a single provider with `--only gemini` (or `luna`, `haiku`).
- If you hit rate limits, lower `--workers` from 8 to 3. Interrupted runs resume where they stopped.
- Per-run outputs: `results/llm_<model>_<mode>_k<k>_n<n>_summary.json`, plus the raw answers in `.jsonl`.
- Logs: `results/logs/`.
- To try stronger models, edit `MODELS` at the top of the script, e.g. `claude-sonnet-5-5` or `gpt-6.2-sol`.
  Each costs about $8-20 for the full run.

### Any other OpenAI-compatible endpoint

`pip install openai`, start a model server, then for example:

    # vLLM on a GPU machine
    vllm serve Qwen/Qwen2.5-14B-Instruct --port 8000
    python analysis/llm_attacker.py --backend openai --base-url http://localhost:8000/v1 \
        --model Qwen/Qwen2.5-14B-Instruct --mode zero --k 1
    # Ollama: --base-url http://localhost:11434/v1 --model qwen2.5:14b
    # Hosted API: --base-url https://api.openai.com/v1 --model <model>, with OPENAI_API_KEY set

Add `--workers 8` for vLLM or hosted APIs (parallel requests), `--workers 1` for Ollama. Recommended four runs: `--mode zero --k 1`, `--mode zero --k 10`, `--mode few --shots 8 --k 1`,
`--mode few --shots 8 --k 10`. Each runs all three tasks (440 prompts at the default 40 episodes per class)
and resumes if interrupted. `--show-prompt` prints the first prompt; `--backend mock` tests the pipeline.

The LLM sees the host's hardware description, the candidate classes (with the public gate-count table), the
reference-circuit time (Level 2) and k observed inferences (time, CPU %, active cores). Memory and energy are
withheld because they drift with collection order. Few-shot examples always come from other devices.

## Notes

- Features: Level 1 uses 10 features, Level 2 uses 11 (see `L1_FEATS`, `L2_FEATS` in `common.py`).
  Labels and anything that encodes them (parameter counts, token counts, model and device IDs) are never inputs.
- Run-order confound: on every device the workloads ran in a fixed order in one process, and memory
  footprint drifts with that order. `ablate.py` and `l1.py` therefore also report drift-robust feature sets.
- Host calibration: an attacker times a known reference circuit on the victim's host and divides
  each observed execution time by it. `calib_robust.py` and `final_l2.py` take the reference from a
  random half of that circuit's runs and remove the reference configuration from the evaluation.
  `calib.py` also contains an earlier calibrated variant that keeps the reference in the test set;
  the paper reports the stricter numbers.
- Matched hardware: per device, the first half of each configuration's inferences trains the model
  and the second half tests it.
- The figure scripts set text with LaTeX (Linux Libertine), so they need a TeX installation with the
  `libertine` and `newtx` packages. To skip LaTeX, set `"text.usetex": False` at the top of each script.
- The original PennyLane workloads and the telemetry-collection code are not part of this package.
