#!/usr/bin/env python3
"""LLM attacker for QPrint: zero-shot (no profiling) and few-shot (in-context examples from other devices).

The LLM sees what a co-located observer would know, and nothing derived from the labels:
  * the victim host's hardware description (CPU model, RAM, OS, GPU),
  * the candidate classes and what is publicly known about them (model descriptions; VQC gate counts),
  * k observed inferences of the victim: execution time, CPU utilisation, active cores.
  * Level 2 only: the median time of a known reference circuit that the attacker ran on the same host
    (Data Re-uploading, 1 qubit, 12 gates); that configuration is excluded from evaluation.
Memory and energy features are deliberately withheld because they drift with collection order (Sec. 6.3).

Backends
  --backend openai : any OpenAI-format chat endpoint: OpenAI, Gemini, Claude, vLLM, Ollama, ...
                     set --base-url and --model; keys are read from OPENAI_API_KEY, GEMINI_API_KEY or
                     ANTHROPIC_API_KEY depending on the URL (any string for local servers)
  --backend mock   : random answers, to test the pipeline without a model

Examples
  # local model served by Ollama:   ollama serve; ollama pull qwen2.5:14b
  python analysis/llm_attacker.py --backend openai --base-url http://localhost:11434/v1 --model qwen2.5:14b
  # vLLM:  vllm serve Qwen/Qwen2.5-14B-Instruct --port 8000
  python analysis/llm_attacker.py --backend openai --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-14B-Instruct
  # few-shot, 10 observations per episode
  python analysis/llm_attacker.py ... --mode few --shots 8 --k 10

Outputs: results/llm_<model>_<mode>_k<k>.jsonl (one line per episode) and ..._summary.json
"""
import argparse, json, os, re, sys, time, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_l1, load_l2
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
REF = "DR_1"

GATES = {"RY-RZ": [6, 16, 26, 36, 46], "RX-RY": [14, 36, 54, 72, 90],
         "HE-CZ": [14, 32, 50, 68, 86], "DR": [12, 28, 44, 60, 76]}

SYSTEM = ("You are assisting an authorised academic side-channel study. All workloads and machines belong to "
          "the researchers. You will see runtime telemetry of an image-classification inference service and must "
          "infer a hidden property of the model. Reason briefly, then answer with a single JSON object on the last "
          "line: {\"label\": <one of the allowed labels>, \"confidence\": <0 to 1>}.")

TASKS = {
    "paradigm": dict(level=1, labels=["classical", "quantum"],
                     classes=("The service runs one of four models, all simulated on the classical host with no QPU:\n"
                              "- classical: a small 4-layer CNN, or YOLO26n-CLS (nano image classifier), in PyTorch;\n"
                              "- quantum: the same kind of models with a hybrid head that simulates a 5-qubit, "
                              "4-layer variational quantum circuit in PennyLane (statevector simulator) per inference.\n"
                              "Inputs are MNIST, Fashion-MNIST or CIFAR-10 images, one image per inference.")),
    "qubits": dict(level=2, labels=["1", "2", "3", "4", "5"],
                   classes=None),
    "family": dict(level=2, labels=["RY-RZ", "RX-RY", "HE-CZ", "DR"],
                   classes=None),
}

L2_CLASSES = ("The service runs a variational quantum classifier simulated with PennyLane's statevector simulator "
              "on the classical host (no QPU). It has 1 to 5 qubits, 4 layers, and one of four circuit families:\n"
              "- RY-RZ: RY/RZ rotations, linear CNOT chain\n- RX-RY: RX/RY rotations, ring of CNOTs\n"
              "- HE-CZ: Hadamard + RY(x) encoding, RX/RY/RZ rotations, linear CZ chain\n"
              "- DR: data re-uploading, input re-encoded in every layer\n"
              "Gates per inference (family: 1,2,3,4,5 qubits): " +
              "; ".join(f"{f}: {','.join(map(str, g))}" for f, g in GATES.items()) + ".")


def host(row):
    gpu = row.get("gpu_model")
    gpu = gpu if isinstance(gpu, str) and gpu.strip() and gpu.lower() not in ("nan", "none") else "none"
    return (f"Host: CPU {row['cpu_model']}; RAM {row['system_ram_total_gb']:.0f} GB; OS {row['os_full_name']}; "
            f"GPU {gpu}.")


def obs_text(g):
    lines = [f"  {i+1}. time {r.execution_time_sec*1000:.2f} ms, CPU {r.cpu_usage_pct:.0f}%, "
             f"cores active {int(r.cpu_cores_used)}" for i, r in enumerate(g.itertuples())]
    t = g.execution_time_sec.values * 1000
    s = f"Observed {len(g)} inference(s) of the victim:\n" + "\n".join(lines)
    if len(g) > 1:
        s += f"\n  median time {np.median(t):.2f} ms (IQR {np.percentile(t,25):.2f}-{np.percentile(t,75):.2f})"
    return s


def episode_text(task, ep):
    parts = [host(ep["host"])]
    if TASKS[task]["level"] == 2:
        parts.append(f"Reference: on this host the attacker ran its own known circuit (DR, 1 qubit, 12 gates); "
                     f"median time {ep['ref_ms']:.2f} ms.")
    parts.append(obs_text(ep["obs"]))
    return "\n".join(parts)


def build_prompt(task, ep, shots):
    classes = TASKS[task]["classes"] or L2_CLASSES
    labels = TASKS[task]["labels"]
    msg = [classes, f"Allowed labels: {labels}."]
    if shots:
        msg.append("Labelled examples from OTHER machines:")
        for s in shots:
            msg.append(episode_text(task, s) + f"\nAnswer: {{\"label\": \"{s['label']}\"}}")
    msg.append("Now the victim:\n" + episode_text(task, ep))
    msg.append({"paradigm": "Is the victim model classical or quantum (hybrid)?",
                "qubits": "How many qubits does the victim circuit have?",
                "family": "Which circuit family does the victim use?"}[task])
    return "\n\n".join(msg)


# ------------------------------------------------------------------------------------- data
def make_episodes(task, k, n_per_class, seed):
    rng = np.random.default_rng(seed)
    if TASKS[task]["level"] == 1:
        df = load_l1(); df["label"] = np.where(df.quantum == 1, "quantum", "classical")
        df["cfg"] = df.model_type + "|" + df.dataset
    else:
        df = load_l2()
        half = df[df.config == REF].groupby("device_short_id").sample(frac=0.5, random_state=0)
        ref = half.groupby("device_short_id").execution_time_sec.median() * 1000
        df = df[df.config != REF].copy(); df["ref_ms"] = df.device_short_id.map(ref)
        df["label"] = df.qubits.astype(str) if task == "qubits" else df.family
        df["cfg"] = df.config
    eps = []
    for lab, gl in df.groupby("label"):
        units = gl.groupby(["device_short_id", "cfg"]).indices        # one unit = one victim workload on one host
        keys = list(units)
        for j in rng.choice(len(keys), size=min(n_per_class, len(keys)), replace=len(keys) < n_per_class):
            idx = gl.index[units[keys[j]]]
            pick = rng.choice(idx, size=min(k, len(idx)), replace=False)
            g = df.loc[pick]
            eps.append(dict(device=keys[j][0], cfg=keys[j][1], label=lab, obs=g, host=g.iloc[0],
                            ref_ms=float(g.iloc[0]["ref_ms"]) if "ref_ms" in g else None))
    rng.shuffle(eps)
    return eps, df


def pick_shots(df, task, ep, n, k, rng):
    """In-context examples from devices other than the victim's, balanced over labels."""
    other = df[df.device_short_id != ep["device"]]
    labs = TASKS[task]["labels"]; shots = []
    for i in range(n):
        gl = other[other.label == labs[i % len(labs)]]
        d, c = gl.groupby(["device_short_id", "cfg"]).size().sample(1, random_state=int(rng.integers(1e9))).index[0]
        g = gl[(gl.device_short_id == d) & (gl.cfg == c)].sample(min(k, 72), random_state=int(rng.integers(1e9)))
        shots.append(dict(label=labs[i % len(labs)], obs=g, host=g.iloc[0],
                          ref_ms=float(g.iloc[0]["ref_ms"]) if "ref_ms" in g else None))
    rng.shuffle(shots)
    return shots


# ------------------------------------------------------------------------------------- LLM
class Mock:
    def __init__(self, seed=0): self.rng = np.random.default_rng(seed)
    def __call__(self, prompt, labels):
        return f'{{"label": "{labels[self.rng.integers(len(labels))]}", "confidence": 0.5}}'


class OpenAICompat:
    """Any OpenAI-format chat endpoint. Works with OpenAI, Gemini and Claude:
       OpenAI  --base-url https://api.openai.com/v1                              (key: OPENAI_API_KEY)
       Gemini  --base-url https://generativelanguage.googleapis.com/v1beta/openai/ (key: GEMINI_API_KEY)
       Claude  --base-url https://api.anthropic.com/v1/                          (key: ANTHROPIC_API_KEY)
    Parameters a model rejects (temperature on reasoning / recent Claude models, max_tokens on OpenAI
    reasoning models) are dropped or renamed automatically after the first 400 error."""
    KEYS = {"googleapis": "GEMINI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}

    def __init__(self, model, base_url, temperature, max_tokens, reasoning_effort=None):
        from openai import OpenAI
        env = next((v for k, v in self.KEYS.items() if k in base_url), "OPENAI_API_KEY")
        key = os.environ.get(env) or os.environ.get("OPENAI_API_KEY", "sk-")
        self.c = OpenAI(base_url=base_url, api_key=key, max_retries=0, timeout=300)
        self.model = model
        self.params = {"temperature": temperature, "max_tokens": max_tokens}
        if reasoning_effort:
            self.params["reasoning_effort"] = reasoning_effort
        self.lock = threading.Lock()

    def _adapt(self, err):
        """Return True if the error names a parameter we can drop or rename. Safe with parallel workers:
        if another thread already fixed the parameter, this thread simply retries."""
        msg = str(err).lower(); fixable = False
        with self.lock:
            before = dict(self.params)
            if "temperature" in msg:
                self.params.pop("temperature", None); fixable = True
            if "max_tokens" in msg and "max_completion_tokens" in msg:
                if "max_tokens" in self.params:
                    self.params["max_completion_tokens"] = self.params.pop("max_tokens")
                fixable = True
            if "reasoning_effort" in msg:
                self.params.pop("reasoning_effort", None); fixable = True
            if self.params != before:
                print(f"  [adjusted request parameters: {self.params}]", flush=True)
        return fixable

    def __call__(self, prompt, labels):
        err = None
        for attempt in range(8):
            try:
                r = self.c.chat.completions.create(model=self.model, messages=[
                    {"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}], **dict(self.params))
                return r.choices[0].message.content or ""
            except Exception as e:
                err = e
                code = getattr(e, "status_code", None)
                if code == 400 and self._adapt(e):
                    continue                            # retry at once with corrected parameters
                if code in (400, 401, 403, 404):
                    raise                               # wrong model name, key or request: stop early
                time.sleep(min(60, 2 ** attempt))       # rate limit / server error: back off
        raise err


def parse(text, labels):
    m = re.findall(r"\{[^{}]*\"label\"[^{}]*\}", text or "")
    cand = None
    if m:
        try: cand = str(json.loads(m[-1])["label"]).strip()
        except Exception: pass
    if cand is None:                                   # fall back to the last allowed label mentioned
        hits = [(text.rfind(l), l) for l in labels if l in (text or "")]
        cand = max(hits)[1] if hits else None
    norm = {l.lower(): l for l in labels}
    return norm.get(str(cand).lower().replace(" qubits", "").replace(" qubit", "")) if cand else None


# ------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="all", choices=["all", "paradigm", "qubits", "family"])
    ap.add_argument("--mode", default="zero", choices=["zero", "few"])
    ap.add_argument("--shots", type=int, default=8)
    ap.add_argument("--k", type=int, default=1, help="observed inferences per episode")
    ap.add_argument("--n-per-class", type=int, default=40)
    ap.add_argument("--backend", default="openai", choices=["openai", "mock"])
    ap.add_argument("--model", default="mock")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=2000,
                    help="includes hidden reasoning tokens on thinking models; raise it if answers come back empty")
    ap.add_argument("--reasoning-effort", default=None, choices=[None, "none", "low", "medium", "high"],
                    help="OpenAI/Gemini thinking level (ignored by Claude's compatibility layer)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8, help="parallel requests (vLLM/API batch them; use 1-2 for Ollama)")
    ap.add_argument("--show-prompt", action="store_true", help="print the first prompt and exit")
    a = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    llm = Mock(a.seed) if a.backend == "mock" else OpenAICompat(a.model, a.base_url, a.temperature, a.max_tokens, a.reasoning_effort)
    mode = f"few{a.shots}" if a.mode == "few" else "zero"
    tag = f"llm_{re.sub(r'[^A-Za-z0-9.-]+', '-', a.model)}_{mode}_k{a.k}_n{a.n_per_class}"
    summary = {}
    for task in (["paradigm", "qubits", "family"] if a.task == "all" else [a.task]):
        eps, df = make_episodes(task, a.k, a.n_per_class, a.seed)
        labels = TASKS[task]["labels"]; rng = np.random.default_rng(a.seed + 1)
        log = os.path.join(RESULTS, f"{tag}_{task}.jsonl")
        done = {}
        if os.path.exists(log):                         # resume
            for line in open(log):
                r = json.loads(line); done[r["i"]] = r
        todo = []
        for i, ep in enumerate(eps):                    # prompts are built up front, so runs are reproducible
            if i in done: continue
            shots = pick_shots(df, task, ep, a.shots, a.k, rng) if a.mode == "few" else []
            todo.append((i, ep, build_prompt(task, ep, shots)))
        if a.show_prompt:
            print(todo[0][2] if todo else "(all episodes already done)"); return
        lock = threading.Lock(); t0 = time.time()

        def work(item):
            i, ep, prompt = item
            out = llm(prompt, labels)
            return dict(i=i, device=ep["device"], cfg=ep["cfg"], true=ep["label"], pred=parse(out, labels),
                        raw=out[-400:])

        with open(log, "a") as f, ThreadPoolExecutor(max_workers=max(1, a.workers)) as pool:
            for n, rec in enumerate(pool.map(work, todo), 1):
                with lock:
                    f.write(json.dumps(rec) + "\n"); f.flush(); done[rec["i"]] = rec
                if n % 20 == 0 or n == len(todo):
                    el = time.time() - t0
                    print(f"  {task}: {n}/{len(todo)}  ({el/n:.1f} s/prompt, ~{el/n*(len(todo)-n)/60:.0f} min left)", flush=True)
        recs = [done[i] for i in sorted(done)]
        y = [r["true"] for r in recs]; p = [r["pred"] or "INVALID" for r in recs]
        res = dict(n=len(recs), invalid=100 * np.mean([q == "INVALID" for q in p]),
                   acc=100 * accuracy_score(y, p), macro_f1=100 * f1_score(y, p, labels=labels, average="macro", zero_division=0),
                   kappa=cohen_kappa_score(y, p), chance=100 / len(labels),
                   confusion=dict(labels=labels + ["INVALID"],
                                  matrix=confusion_matrix(y, p, labels=labels + ["INVALID"]).tolist()))
        summary[task] = res
        print(f"{task:8s} n={res['n']} acc={res['acc']:.1f}% (chance {res['chance']:.1f}) "
              f"kappa={res['kappa']:.3f} invalid={res['invalid']:.1f}%", flush=True)
    json.dump(dict(args=vars(a), results=summary), open(os.path.join(RESULTS, f"{tag}_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
