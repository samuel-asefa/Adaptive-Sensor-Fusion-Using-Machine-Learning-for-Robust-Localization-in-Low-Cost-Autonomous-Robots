import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

from src.provenance import ROOT, environment_info, git_info, sha256_file, source_hashes, utc_now


def run(cmd, log, env):
    print(f"\n$ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, env=env)
    entry = {"command": " ".join([Path(cmd[0]).name, *cmd[1:]]), "exit_code": proc.returncode, "seconds": round(time.time() - t0, 1)}
    log.append(entry)
    if proc.returncode != 0:
        raise SystemExit(f"step failed ({proc.returncode}): {entry['command']}")
    return entry


def hash_tree(paths) -> dict:
    out = {}
    for base in paths:
        base = Path(base)
        if base.is_file():
            out[str(base)] = sha256_file(base)
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.name not in (".DS_Store", "run_manifest.json"):
                out[str(p)] = sha256_file(p)
    return out


def main():
    parser = argparse.ArgumentParser(description="Run the first study from start to finish")
    parser.add_argument("--smoke", action="store_true", help="Small end-to-end check in --work_dir")
    parser.add_argument("--work_dir", default=None, help="Output root for --smoke runs")
    parser.add_argument("--skip_tests", action="store_true")
    args = parser.parse_args()

    py = sys.executable
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"}
    log = []
    started = utc_now()

    if args.smoke:
        if not args.work_dir:
            raise SystemExit("--smoke requires --work_dir outside the active results")
        root = Path(args.work_dir).resolve()
        data_dir, model_dir, results_dir, figures_dir = (root / d for d in ("data", "models", "results", "figures"))
        train_extra = ["--train-episodes", "16", "--val-episodes", "4", "--test-episodes", "4", "--epochs", "3"]
        sim_extra = ["--smoke"]
        fig_extra = ["--allow_smoke"]
    else:
        data_dir, model_dir, results_dir, figures_dir = (Path(d) for d in ("data", "models", "results", "figures"))
        train_extra, sim_extra, fig_extra = [], [], []

    if not args.skip_tests:
        run([py, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"], log, env)
    run([py, "train.py", "--data_dir", str(data_dir), "--model_dir", str(model_dir), "--quiet", *train_extra], log, env)
    model_path = model_dir / "confidence_net.pth"
    run([py, "run_simulation.py", "--model_path", str(model_path), "--results_dir", str(results_dir), "--quiet",
         *sim_extra], log, env)
    run([py, "generate_figures.py", "--results_dir", str(results_dir), "--model_path", str(model_path),
         "--figures_dir", str(figures_dir), *fig_extra], log, env)

    protocol = json.loads((results_dir / "protocol.json").read_text())
    eval_results = json.loads((model_dir / "eval_results.json").read_text())
    src_now = source_hashes()
    manifest = {
        "manifest_version": 1,
        "started_utc": started,
        "finished_utc": utc_now(),
        "mode": protocol["protocol"]["mode"],
        "reproduce_command": " ".join([Path(py).name, "reproduce.py", *sys.argv[1:]]),
        "steps": log,
        "run_id": protocol["run_id"],
        "git": git_info(),
        "source_note": "The hashes below identify the exact source used. uncommitted_paths lists local changes at the end of the run.",
        "source": {
            "combined_sha256_at_evaluation": protocol["source_combined_sha256"],
            "combined_sha256_at_manifest": src_now["combined_sha256"],
            "unchanged_since_evaluation": protocol["source_combined_sha256"] == src_now["combined_sha256"],
            "files": src_now["files"],
        },
        "protocol_sha256": sha256_file(results_dir / "protocol.json"),
        "environment": environment_info(),
        "model": {
            "path": str(model_path),
            "sha256": sha256_file(model_path),
            "best_epoch": eval_results["best_epoch"],
            "epochs_completed": eval_results["epochs_completed"],
            "dataset_sha256": eval_results["dataset_sha256"],
            "preprocessing_sha256": sha256_file(data_dir / "preprocessing.json"),
            "noise_calibration_sha256": sha256_file(data_dir / "noise_calibration.json"),
            "partition_counts": eval_results["partition_counts"],
        },
        "outputs": hash_tree([data_dir, model_dir, results_dir, figures_dir]),
    }
    out = results_dir / "run_manifest.json"
    out.write_text(json.dumps(manifest, indent=2))
    print(f"\nPipeline complete. Manifest: {out}")


if __name__ == "__main__":
    main()
