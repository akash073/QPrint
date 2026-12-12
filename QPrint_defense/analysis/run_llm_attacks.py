#!/usr/bin/env python3
"""One command to run the LLM attacker with cheap models from OpenAI, Anthropic and Google.

  export OPENAI_API_KEY=...      # any provider whose key is missing is skipped
  export ANTHROPIC_API_KEY=...
  export GEMINI_API_KEY=...

  python analysis/run_llm_attacks.py --check     # 1 tiny request per provider: keys and model names work?
  python analysis/run_llm_attacks.py --test      # ~25 prompts per model (zero-shot, k=1): check cost in dashboards
  python analysis/run_llm_attacks.py             # full: 4 configurations x 3 tasks per model (~440 prompts each)
  python analysis/run_llm_attacks.py --summary   # (re)build results/llm_results.csv and .md

Providers run in parallel; configurations within a provider run one after another. Interrupted runs resume.
Edit MODELS below to change models (e.g. add stronger ones).
"""
import argparse, glob, json, os, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
RESULTS = os.path.join(ROOT, "results")

MODELS = [
    # name shown in the table,  model ID,              endpoint,                                                   key variable,       extra flags
    dict(name="OpenAI gpt-6-luna",      model="gpt-6-luna",
         url="https://api.openai.com/v1",                               key="OPENAI_API_KEY",    extra=[]),
    dict(name="Claude Haiku 5.5",       model="claude-haiku-5-5",
         url="https://api.anthropic.com/v1/",                           key="ANTHROPIC_API_KEY", extra=[]),
    dict(name="Gemini 2.5 Flash-Lite",  model="gemini-2.5-flash-lite",
         url="https://generativelanguage.googleapis.com/v1beta/openai/", key="GEMINI_API_KEY",   extra=["--reasoning-effort", "none"]),
]
CONFIGS = [("zero", 1), ("zero", 10), ("few", 1), ("few", 10)]
SHOTS, N_PER_CLASS, WORKERS = 8, 40, 8


def cmd(m, mode, k, n, workers):
    c = [sys.executable, os.path.join(HERE, "llm_attacker.py"), "--backend", "openai", "--base-url", m["url"],
         "--model", m["model"], "--mode", mode, "--k", str(k), "--n-per-class", str(n), "--workers", str(workers)]
    if mode == "few":
        c += ["--shots", str(SHOTS)]
    return c + m["extra"]


def check(m):
    from openai import OpenAI
    c = OpenAI(base_url=m["url"], api_key=os.environ[m["key"]], max_retries=0, timeout=60)
    for params in ({"max_tokens": 20, "temperature": 0}, {"max_tokens": 20}, {"max_completion_tokens": 20}):
        try:
            r = c.chat.completions.create(model=m["model"], messages=[{"role": "user", "content": "Reply with OK."}], **params)
            return f"OK   ({(r.choices[0].message.content or '').strip()[:20]!r})"
        except Exception as e:
            last = e
            if getattr(e, "status_code", None) != 400:
                break
    return f"FAIL {type(last).__name__}: {str(last)[:200]}"


def run_provider(m, configs, n, workers, logdir):
    log = os.path.join(logdir, f"{m['model']}.log")
    with open(log, "a") as f:
        for mode, k in configs:
            f.write(f"\n===== {m['name']}  mode={mode} k={k} n={n}  {time.ctime()}\n"); f.flush()
            rc = subprocess.call(cmd(m, mode, k, n, workers), stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
            print(f"[{m['name']}] mode={mode} k={k}: {'done' if rc == 0 else f'FAILED (exit {rc}), see {log}'}", flush=True)
            if rc != 0:
                return


def summary():
    import pandas as pd
    rows = []
    for p in sorted(glob.glob(os.path.join(RESULTS, "llm_*_summary.json"))):
        s = json.load(open(p)); a = s["args"]
        name = next((m["name"] for m in MODELS if m["model"] == a["model"]), a["model"])
        for task, r in s["results"].items():
            rows.append(dict(model=name, model_id=a["model"], mode=("few-shot" if a["mode"] == "few" else "zero-shot"),
                             k=a["k"], n_per_class=a["n_per_class"], task=task, n=r["n"], acc=round(r["acc"], 1),
                             chance=round(r["chance"], 1), kappa=round(r["kappa"], 3), invalid_pct=round(r["invalid"], 1)))
    if not rows:
        print("no results yet"); return
    df = pd.DataFrame(rows).sort_values(["n_per_class", "task", "model", "mode", "k"])
    df.to_csv(os.path.join(RESULTS, "llm_results.csv"), index=False)
    piv = df[df.n_per_class == df.n_per_class.max()].pivot_table(
        index=["model", "mode", "k"], columns="task", values="acc").reindex(columns=["paradigm", "qubits", "family"])
    lines = ["| model | mode | k | " + " | ".join(piv.columns) + " |", "|---|---|---|" + "---|" * len(piv.columns)]
    for (mod, mo, k), r in piv.iterrows():
        lines.append(f"| {mod} | {mo} | {k} | " + " | ".join("" if pd.isna(v) else f"{v:.1f}" for v in r) + " |")
    md = "Accuracy (%) of LLM attackers. Chance: paradigm 50, qubits 20, family 25.\n\n" + "\n".join(lines)
    open(os.path.join(RESULTS, "llm_results.md"), "w").write(md + "\n")
    print(md); print(f"\nfull table: {os.path.join(RESULTS, 'llm_results.csv')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true"); ap.add_argument("--test", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--only", nargs="*", help="run only models whose ID contains one of these strings")
    ap.add_argument("--workers", type=int, default=WORKERS)
    a = ap.parse_args()
    if a.summary:
        return summary()
    models = [m for m in MODELS if not a.only or any(o in m["model"] for o in a.only)]
    ready = []
    for m in models:
        if os.environ.get(m["key"]):
            ready.append(m)
        else:
            print(f"skip {m['name']}: {m['key']} not set")
    if not ready:
        sys.exit("No API keys set. Export OPENAI_API_KEY, ANTHROPIC_API_KEY and/or GEMINI_API_KEY.")
    if a.check:
        for m in ready:
            print(f"{m['name']:24s} {check(m)}")
        return
    configs, n = ([("zero", 1)], 5) if a.test else (CONFIGS, N_PER_CLASS)
    logdir = os.path.join(RESULTS, "logs"); os.makedirs(logdir, exist_ok=True)
    print(f"{'TEST' if a.test else 'FULL'} run: {len(ready)} model(s) x {len(configs)} configuration(s); "
          f"logs in {logdir}", flush=True)
    t0 = time.time()
    th = [threading.Thread(target=run_provider, args=(m, configs, n, a.workers, logdir)) for m in ready]
    [t.start() for t in th]; [t.join() for t in th]
    print(f"finished in {(time.time() - t0) / 60:.1f} min\n"); summary()


if __name__ == "__main__":
    main()
