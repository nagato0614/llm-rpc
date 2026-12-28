"""Compare raw GGUF metadata without mapping tensor payloads."""

import hashlib, json, struct, sys


def read(path):
    with open(path, "rb") as file:

        def get(fmt):
            return struct.unpack("<" + fmt, file.read(struct.calcsize("<" + fmt)))[0]

        def string():
            return file.read(get("Q"))

        def value(t):
            if t == 8:
                return string()
            if t == 9:
                kind, n = get("I"), get("Q")
                return [value(kind) for _ in range(n)]
            return get("BbHhIif?xxQqd"[t])

        assert file.read(4) == b"GGUF" and get("I") == 3
        n, m = get("Q"), get("Q")
        meta = {}
        for i in range(m):
            k = string().decode()
            pos = file.tell()
            v = value(get("I"))
            if isinstance(v, (bytes, list)):
                end = file.tell()
                file.seek(pos)
                v = [len(v), hashlib.sha256(file.read(end - pos)).hexdigest()]
            meta[k] = v
        tensors = {}
        for i in range(n):
            k = string().decode()
            tensors[k] = [[get("Q") for _ in range(get("I"))], get("I")]
            get("Q")
        return meta, tensors


if __name__ == "__main__":
    a, x = read(sys.argv[1])
    b, y = read(sys.argv[2])
    keys = sorted(
        k
        for k in a.keys() | b.keys()
        if k.startswith(("tokenizer.", "nemochonk.", "general.architecture"))
    )
    print(
        json.dumps(
            dict(
                diff={k: [a.get(k), b.get(k)] for k in keys if a.get(k) != b.get(k)},
                same={k: a[k] for k in keys if a.get(k) == b.get(k)},
                draft=y,
                base={k: x[k] for k in ("token_embd.weight", "output.weight")},
            ),
            indent=2,
        )
    )
