"""Replay registration checks in a temporary tree. Server launch is forbidden."""

from pathlib import Path
import argparse, tempfile
from unittest.mock import patch
import main
from runtime import read


def check():
    reference = read("references.json")
    original = main.runs / reference["run"]
    with tempfile.TemporaryDirectory() as tmp, patch.object(
        main, "runs", Path(tmp)
    ), patch.object(
        main, "launch", side_effect=AssertionError("unexpected launch")
    ) as start, patch.object(
        main, "generate", side_effect=AssertionError("unexpected inference")
    ) as generate:
        (Path(tmp) / original.name).symlink_to(original, target_is_directory=True)
        main.execute(
            argparse.Namespace(
                self_test=False,
                regrade=None,
                resume=None,
                candidate="l2-original",
                baseline="plain,stable",
                replace_diagnostic_l2=False,
            )
        )
        (dest,) = [p for p in Path(tmp).iterdir() if not p.is_symlink()]
        assert read(dest / "meta.json")["limit"] == 1800
        assert len(list(dest.glob("[01]-*/reuse.txt"))) == 6
        assert read(dest / "grades.json") == read(original / "grades.json")
        assert not start.called and not generate.called
        print("Pinned P/S and unchanged B reused. No inference. PASS")


if __name__ == "__main__":
    check()
