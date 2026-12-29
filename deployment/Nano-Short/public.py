import gzip, hashlib, json, subprocess, random
from pathlib import Path

G = "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl"
H = "https://raw.githubusercontent.com/openai/human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz"
M = "https://huggingface.co/datasets/cais/mmlu/resolve/c30699e8356da336a370243923dbaf21066bb9fe/{}/test-00000-of-00001.parquet"


def prepare():
    import pyarrow.parquet as pq

    files = {}

    def get(name, url):
        p = Path("data") / name
        p.parent.mkdir(exist_ok=True)
        if not p.exists():
            subprocess.run(
                ["curl", "-fsSL", "--retry", "2", url, "-o", str(p) + ".tmp"],
                check=True,
            )
            Path(str(p) + ".tmp").replace(p)
        files[name] = dict(
            url=url, license="MIT", sha256=hashlib.sha256(p.read_bytes()).hexdigest()
        )
        return p

    def sample(rows, n):
        return [
            (i, rows[i]) for i in sorted(random.Random(42).sample(range(len(rows)), n))
        ]

    g = sample(list(map(json.loads, get("gsm", G).read_bytes().splitlines())), 6)
    h = sample(
        sorted(
            map(json.loads, gzip.decompress(get("he", H).read_bytes()).splitlines()),
            key=lambda x: int(x["task_id"].split("/")[-1]),
        ),
        6,
    )
    m = []
    for name in ["college_computer_science", "abstract_algebra", "formal_logic"]:
        m.extend(
            (name, i, x)
            for i, x in sample(pq.read_table(get(name, M.format(name))).to_pylist(), 2)
        )
    lock = Path("sources.json")
    if lock.exists():
        assert json.loads(lock.read_text()) == files
    else:
        lock.write_text(json.dumps(files, indent=2))
    return g, h, m


if __name__ == "__main__":
    for rows in prepare():
        print([r[:-1] for r in rows])
