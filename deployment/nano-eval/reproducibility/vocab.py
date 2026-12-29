from analyze import D, W, json, struct


def tokens():
    # Preserve the GGUF token spelling, including whitespace and byte markers.
    with open((D / "hashes").read_text().splitlines()[0].split()[1], "rb") as f:

        def num(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def string():
            return f.read(num("Q")).decode("utf8")

        def value(t):
            if t == 8:
                return string()
            if t == 9:
                kind = num("I")
                return [value(kind) for _ in range(num("Q"))]
            return num("BbHhIif?xxQqd"[t])

        assert f.read(4) == b"GGUF" and num("I") == 3
        num("Q")
        for _ in range(num("Q")):
            key = string()
            v = value(num("I"))
            if key == "tokenizer.ggml.tokens":
                assert len(v) == 262144
                return v
    raise ValueError("missing tokens")


if __name__ == "__main__":
    vocab = tokens()
    used = set()
    for path in (W / "raw").iterdir():
        if path.suffix:
            continue
        for line in path.read_text().splitlines():
            data = json.loads(line)
            used.add(data[0])
            used.update(entry[0] for group in data[-2:] for entry in group)
    (W / "pieces.json").write_text(
        json.dumps({i: vocab[i] for i in sorted(used)}, ensure_ascii=False)
    )
