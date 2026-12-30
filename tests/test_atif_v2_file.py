"""Reading an ATIF v2 file that the agent under test wrote, so nothing in it can be trusted."""

from __future__ import annotations

import os

import pytest

from traceroot_harbor import atif_v2
from traceroot_harbor.atif_v2 import read_document

from .conftest import v2_file


def _step(step_id, text="x"):
    return {"step_id": step_id, "source": "agent", "content": [{"text": text}]}


GOOD = v2_file({"main": ({}, [_step(1, "go"), _step(2, "one")])}).encode()


def _read(tmp_path, content):
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / atif_v2.FILE_NAME).write_bytes(content)
    warnings: list[str] = []
    return read_document(tmp_path, warnings), warnings


def test_a_file_becomes_runs_with_parents_first(tmp_path):
    runs = {
        "child": ({"parent_trajectory_id": "main"}, [_step(1)]),
        "main": ({}, [_step(1), _step(2)]),
        "lost": ({"parent_trajectory_id": "gone"}, [_step(1)]),
    }
    document, warnings = _read(tmp_path, v2_file(runs).encode())
    assert document.schema_version == "ATIF-v2.0"
    assert [(r.id, r.parent, len(r.steps)) for r in document.runs] == [
        ("main", None, 2),
        ("lost", None, 1),
        ("child", "main", 1),
    ]
    assert warnings == []


def test_no_file_is_no_problem(tmp_path):
    warnings: list[str] = []
    assert read_document(tmp_path, warnings) is None and warnings == []


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"\xff\xfe\x00",
        b"[1]\nnull\n",
        GOOD.replace(b"ATIF-v2.0", b"ATIF-v3.0"),
        GOOD.split(b"\n")[0],
        b"[" * 200_000,
    ],
)
def test_unusable_file_is_named_in_a_warning(tmp_path, content):
    document, warnings = _read(tmp_path, content)
    assert document is None
    assert ["was not imported" in w for w in warnings] == [True]


@pytest.mark.parametrize(
    "bad",
    [
        b'{"type": "step", "trajectory_id": "main", "st',  # the writer was killed
        b'{"type": "step", "trajectory_id": "main", "step": "text"}',
        b" " * 300 + b"{}",  # over the line limit set below
    ],
)
def test_bad_lines_are_skipped_with_a_warning(tmp_path, monkeypatch, bad):
    monkeypatch.setattr(atif_v2, "MAX_LINE_BYTES", 290)
    document, warnings = _read(tmp_path, GOOD + bad)
    assert [len(run.steps) for run in document.runs] == [2]
    assert any("skipped" in w for w in warnings)


def test_repeated_and_undeclared_trajectories_are_named(tmp_path):
    lines = GOOD.splitlines()
    repeated = lines[1].replace(b'"name": "a"', b'"name": "other"')
    assert repeated != lines[1]
    loose = b'{"type": "step", "trajectory_id": "loose", "step": {"step_id": 1}}'
    document, warnings = _read(tmp_path, b"\n".join([*lines, repeated, loose]))
    assert [run.id for run in document.runs] == ["main", "loose"]
    assert document.runs[0].record["agent"]["name"] == "a"
    assert any("repeated trajectory" in w for w in warnings)
    assert any("no trajectory record" in w for w in warnings)


def test_trajectories_that_are_their_own_ancestor_move_to_the_top(tmp_path):
    runs = {a: ({"parent_trajectory_id": b}, [_step(1)]) for a, b in ("xy", "yx")}
    document, warnings = _read(tmp_path, v2_file(runs).encode())
    assert [(run.id, run.parent) for run in document.runs] == [("x", None), ("y", "x")]
    assert any("their own ancestor" in w for w in warnings)


@pytest.mark.parametrize(
    ("limit", "value", "sign"),
    [("MAX_RECORDS", 5, "has more than 5"), ("MAX_RUN_DEPTH", 2, "nested too deeply")],
)
def test_limits_on_hostile_files(tmp_path, monkeypatch, limit, value, sign):
    links = {"a": {}, "b": {"parent_trajectory_id": "a"}, "c": {"parent_trajectory_id": "b"}}
    content = v2_file({name: (link, [_step(1)]) for name, link in links.items()}).encode()
    document, warnings = _read(tmp_path / "default", content)
    assert [run.parent for run in document.runs] == [None, "a", "b"] and warnings == []
    monkeypatch.setattr(atif_v2, limit, value)
    assert sign in str(_read(tmp_path / "limited", content)[1])


def test_links_pipes_and_large_files_are_refused(tmp_path, monkeypatch):
    dirs = [tmp_path / name for name in "abcde"]
    for d in dirs[:4]:
        d.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.write_bytes(GOOD)
    (dirs[0] / atif_v2.FILE_NAME).symlink_to(elsewhere)
    os.mkfifo(dirs[1] / atif_v2.FILE_NAME)
    (dirs[2] / atif_v2.FILE_NAME).write_bytes(GOOD * 10)
    (dirs[3] / atif_v2.EVENTS_FILE_NAME).write_bytes(GOOD)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / atif_v2.FILE_NAME).write_bytes(GOOD)
    dirs[4].symlink_to(outside)
    monkeypatch.setattr(atif_v2, "MAX_FILE_BYTES", len(GOOD) * 5)
    reasons = ["symbolic link", "not a regular file", "larger than", "only the event stream"]
    for directory, reason in zip(dirs, [*reasons, "symbolic link"], strict=True):
        warnings: list[str] = []
        assert read_document(directory, warnings) is None
        assert reason in warnings[0]


def test_a_later_snapshot_extends_an_earlier_one(tmp_path):
    first, _ = _read(tmp_path, GOOD)
    later, _ = _read(tmp_path, GOOD + b'{"type": "step", "trajectory_id": "main", "step": {}}')
    assert later.extends(first) and not first.extends(later)


def test_steps_nested_too_deeply_to_compare_do_not_stop_the_job():
    def nested():
        value = []
        for _ in range(100_000):
            value = [value]
        return atif_v2.Document("ATIF-v2.0", [atif_v2.Run("main", steps=[{"x": value}])])

    assert nested().extends(nested())
