import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from experiments.cct_20261130_v3.state import Journal, _read_packet, _unlink


def test_writer_exit_resume_and_compact_cleanup(tmp_path):
    binding = {"study_id": "cct_20261130_v3", "run_id": "synthetic-restart"}
    script = """
import sys
import torch
from experiments.cct_20261130_v3.state import Journal
j = Journal(sys.argv[1], {'study_id':'cct_20261130_v3','run_id':'synthetic-restart'})
with j.writer():
    a = j.new_attempt('cpu')
    gen = torch.Generator().manual_seed(2022)
    values = torch.rand(5, generator=gen)
    j.commit_epoch(a, {'epoch':1,'global_step':5,'cursor':5,'permutation':list(range(5)),
                       'generator':gen.get_state(),'values':values})
"""
    journal = Journal(tmp_path, binding)
    owned = []
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=True,
                   env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    with journal.writer():
        try:
            recovered, receipt = journal.recover()
            owned.append(receipt["name"])
            generator = torch.Generator()
            generator.set_state(recovered["generator"])
            resumed = torch.cat((recovered["values"], torch.rand(7, generator=generator)))
            expected = torch.rand(12, generator=torch.Generator().manual_seed(2022))
            assert torch.equal(resumed, expected)
            a = journal.new_attempt("cpu")
            state = dict(epoch=2, global_step=12, cursor=7, permutation=list(range(7)), values=resumed)
            epoch_receipt = journal.commit_epoch(a, state)
            owned.append(epoch_receipt["name"])
            compact = journal.commit_model(a, "online-selected", "online", 1, {"x": resumed}, 5)
            owned.append(compact["name"])
            result = dict(epoch=2, readouts=["online"])
            journal.complete(a, result, {"online-selected": {"model_hash": compact["identity"]["model_hash"]}})
            assert journal.completed() == result
            with pytest.raises(FileNotFoundError):
                _read_packet(epoch_receipt, binding)
            model, readback = journal.read_model("online-selected")
            assert readback == compact and torch.equal(model["x"], expected)
            with pytest.raises(ValueError, match="identity"):
                journal.read_model("online-selected", expected={"epoch": 2})
        finally:
            for name in owned:
                _unlink(name)


def test_refuses_unlink_outside_study():
    with pytest.raises(ValueError, match="outside the CCT namespace"):
        _unlink("phase03_3d_foreign")


def test_search_state_reconciles_committed_and_stale_epoch_metadata(tmp_path):
    from types import SimpleNamespace
    from experiments.cct_20261130_v3.protocol import read
    from experiments.cct_20261130_v3.runner import _committed_epochs

    stale = [tmp_path / name for name in ("search_03.json", "epoch_01.json")]
    for path in stale:
        path.write_text("{}")
    state = dict(phase="search", phase_epoch=2, epoch_record={"epoch": 2},
                 epoch_resources=[{"phase": "search", "epoch": n} for n in (1, 2)])
    _committed_epochs(SimpleNamespace(directory=tmp_path), state, {"generation": "fixture"})
    assert read(tmp_path / "search_02.json") == {"epoch": 2}
    assert all(not path.exists() for path in stale)
