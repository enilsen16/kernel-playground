"""Reproduce the CPU classical vs auto comparison from arXiv:2611.38484."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import tempfile

LOGIC = "cf93ec591556faab6d5d651b8ddb3e800184a323"
PLINOPT = "73d163f9df38881ceede0912782d09694e1f87b6"


# Table 1 of arXiv:2611.38484v1, fastest of the interleaved rounds.
PAPER = {
    ("f", 3456): ("R363/G6", 1.20),
    ("f", 6912): ("R363+4/R633/G6", 1.41),
    ("f", 13824): ("R363+4/R363/G6", 1.71),
    ("d", 3456): ("R363/G4", 1.36),
    ("d", 6912): ("R633+3/R363/G6", 1.72),
    ("d", 13824): ("R363+4/R336/G3", 1.88),
}


def checkout(repo, revision, dest, sparse=()):
    def git(*args):
        subprocess.run(["git", "-C", dest, *args], check=True)

    dest.mkdir(parents=True)
    git("init", "-q")
    git("remote", "add", "origin", f"https://github.com/{repo}.git")
    if sparse:
        git("sparse-checkout", "init", "--cone")
        git("sparse-checkout", "set", *sparse)
    git("fetch", "--depth=1", "--filter=blob:none", "origin", revision)
    git("checkout", "--detach", "FETCH_HEAD")


def build(root):
    checkout("gsidebottom/logic", LOGIC, root,
             ("matmul/fastmm", "matmul/dps48/cand48"))
    checkout("jgdumas/plinopt", PLINOPT, root / "matmul/dps48/plinopt")
    src = root / "matmul/fastmm"
    (src / "build").mkdir(exist_ok=True)
    subprocess.run(["python3", "gen_kernels.py", "build/kernels.h"], cwd=src, check=True)
    subprocess.run(["clang", "-O3", "-mcpu=apple-m1", "-ffp-contract=off", "-Wall",
                    "-Wno-unused-function", "-Ibuild", "bench_fmm.c", "-framework",
                    "Accelerate", "-o", "build/bench_fmm"], cwd=src, check=True)
    return src / "build/bench_fmm"


def summarize(out):
    rows = []
    for path in sorted(out.glob("bench-*.log")):
        _, t, size = path.stem.split("-")
        n = int(size)
        paper_plan, paper_speed = PAPER[t, n]
        data = {}
        for line in path.read_text().splitlines():
            if line.startswith(("classical ", "auto ", "plan=")):
                fields = line.split()
                data[fields[0]] = {
                    k: fields[fields.index(k) + 1] for k in ("min", "med", "err64", "plan")
                }
        base = data["classical"]
        for key in ("auto", "plan=" + paper_plan):
            result = data[key]
            def ratio(field):
                return round(float(base[field]) / float(result[field]), 3)

            rows.append(["f32" if t == "f" else "f64", n, key.split("=")[0], result["plan"],
                         paper_speed, base["min"], result["min"], ratio("min"),
                         base["med"], result["med"], ratio("med"), base["err64"], result["err64"],
                         round(float(result["err64"]) / float(base["err64"]), 3)])
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["precision", "n", "method", "plan", "paper_speedup",
                         "accelerate_min_s", "min_s", "min_speedup",
                         "accelerate_med_s", "med_s", "med_speedup",
                         "accelerate_err", "err", "error_ratio"])
        writer.writerows(sorted(rows))


def run(binary, out):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FMM_")}
    env.update(FMM_EXACT="1", FMM_CALIB_DIR=str(out))

    def measure(name, *args):
        path = out / (name + ".log")
        print(name, flush=True)
        with path.with_suffix(".partial").open("w") as log:
            subprocess.run([binary, *args], stdout=log, env=env, check=True)
        path.with_suffix(".partial").rename(path)

    for t in ("f", "d"):
        measure(f"cal-{t}", "-n", "13824", "-t", t, "-p")
        for n in (3456, 6912, 13824):
            rounds = 5 if n == 3456 or (n == 6912 and t == "f") else 3
            measure(f"bench-{t}-{n}", "-n", str(n), "-t", t, "-r", str(rounds),
                    "-m", f"classical,auto,plan={PAPER[t, n][0]}")
            summarize(out)
            print((out / "summary.csv").read_text(), flush=True)

    # Check timing variability without recomputing the compensated reference.
    env.pop("FMM_EXACT")
    measure("recheck-f64", "-n", "13824", "-t", "d", "-r", "5",
            "-m", f"classical,auto,plan={PAPER['d', 13824][0]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for logs and calibration")
    parser.add_argument("--summarize", action="store_true", help="only parse existing logs")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.summarize:
        summarize(output)
    else:
        output.mkdir(parents=True)
        with tempfile.TemporaryDirectory() as tmp:
            run(build(Path(tmp) / "logic"), output)
