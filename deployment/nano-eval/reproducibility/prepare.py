"""Compile observation-only tools in an isolated sibling of the archive."""

from analyze import D, W, sha, sp

src = W.parent / "src-cache"
sp.run(["g++", "-O3", "-std=c++17", W / "rows.cpp", "-o", W / "rows-check"], check=True)
for hook in ("observe", "routes"):
    code = D / (hook + ".cpp")
    if hook == "routes":
        assert (
            sha(code)
            == "ea4d89bf6e1d1dbe031b620bcc4c23d08ae207f39b0552096c48c75a61f3ef9e"
        )
        original = code.read_text()
        marker = "if (routing && !rc) boundary(ctx,before);"
        assert original.count(marker) == 1
        code = W / "bounds.cpp"
        code.write_text(
            original.replace(
                marker,
                r"""
    if (routing && !rc) {
        if (!target) {
            fprintf(stderr,"BATCH %d %d %u %u\n",before,
                llama_memory_seq_pos_max(llama_get_memory(ctx),0)+1,
                llama_n_batch(ctx),llama_n_ubatch(ctx));
        }
        boundary(ctx,before);
    }""",
            )
        )
    sp.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            *["-I" + str(src / x) for x in ("include", "common", "ggml/include")],
            code,
            "-ldl",
            "-o",
            W / (hook + ".so"),
        ],
        check=True,
    )
