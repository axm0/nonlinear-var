import argparse
import hashlib
import json
from pathlib import Path

import polars as pl
from polars.testing import assert_frame_equal

import nlvar.__main__ as cli
from nlvar import data, surrogate, synthetic


def digest():
    return {p: hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ("results", "models", "docs") for p in sorted(Path(folder).glob("*"))}


def test_the_example_file_is_what_the_script_writes():
    stored = pl.read_csv(synthetic.FILE, comment_prefix="#", try_parse_dates=True)
    assert_frame_equal(stored, synthetic.make(), abs_tol=0.011)


def test_the_example_file_says_it_is_synthetic():
    assert synthetic.FILE.read_text().startswith("# SYNTHETIC DATA")
    header = synthetic.FILE.read_text().splitlines()[1]
    assert not any(name in header for name in data.NAMES)
    assert synthetic.read()["date"].min().year == 2101


def test_demo_runs_the_whole_pipeline_and_leaves_the_real_results_alone(tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setattr(cli, "DEMO", out)
    for module, name in ((cli, "RESULTS"), (data, "DATA"), (surrogate, "MODELS")):
        monkeypatch.setattr(module, name, getattr(module, name))  # restored after the test
    before = digest()
    cli.demo(argparse.Namespace(samples=2048, steps=200, dates=1, threads=2))
    assert digest() == before
    for name in ("validate", "backtest", "explain", "fit_american_put"):
        text = (out / f"{name}.json").read_text()
        assert json.loads(text)["data"].startswith("SYNTHETIC")
        assert '"AAPL"' not in text
    check = json.loads((out / "validate.json").read_text())["result"]
    assert check["dates"] == 1 and check["book"]["mean_full_var"] > 0
    assert (out / "backtest.png").exists()
