# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Test timing attribution using scopes from the timed run."""

import json
import shutil
from contextlib import nullcontext
from threading import RLock
from types import SimpleNamespace

import pytest

from pypto_serving.config.types import DispatchInvocation
from pypto_serving.model.common.runner.l3_dispatch import L3DispatchMixin, PendingL3Dispatch
from pypto_serving.observability.dplb_dspark_timing import (
    enable_single_pass_capture,
    semantic_scope_sites,
    summarize_dispatch,
)


def _scope_layout():
    markers = (
        "Spmd swa_merge_pack_publish_spmd: swa_merge_pack_publish",
        "Spmd swa_merge_pack_publish_spmd_0: swa_merge_pack_publish_0",
        "Spmd csa_merge_pack_publish_spmd: csa_merge_pack_publish",
        "Group hca_raw_attn: MixedKernels",
        "Spmd csa_merge_pack_publish_spmd_0: csa_merge_pack_publish_0",
    )
    return "\n".join(
        "    SIMPLER_SCOPE() {\n"
        "        if ((0 < static_cast<int64_t>(group_tokens))) {\n"
        f"            // {marker}\n"
        "            SIMPLER_SCOPE() {\n"
        "                rt_submit_aiv_task(1, params);\n"
        "            }\n"
        "        }\n"
        "    }"
        for marker in markers
    )


@pytest.fixture
def capture(tmp_path):
    source = tmp_path / "decode.cpp"
    source.write_text(_scope_layout())
    sites = semantic_scope_sites(source)
    records = []
    tag_ranges = ((0, 3), (3, 3), (3, 4), (4, 5), (5, 5))
    all_sites = list(sites)

    def add(site, phase, depth, head):
        records.append(dict(site=site, phase=phase, ring=3, depth=depth, task_window_end=head, run_epoch=7))

    for index, (start, end) in enumerate(tag_ranges):
        parent, child = all_sites[index * 2 : index * 2 + 2]
        add(parent, "begin", 3, start)
        if end > start:
            add(child, "begin", 4, start)
            add(child, "end", 4, end)
        add(parent, "end", 3, end)
    scope = tmp_path / "scope_stats/scope_stats.jsonl"
    scope.parent.mkdir()
    scope.write_text("\n".join(map(json.dumps, [dict(fatal=False, dropped=0, total=len(records)), *records])))
    rows = [
        [0, (3 << 32) + index, index, start, end, 2, 7]
        for index, (start, end) in enumerate(((10, 30), (20, 40), (35, 45), (40, 55), (60, 70), (80, 100)))
    ]
    raw = dict(
        metadata=dict(runtime="tensormap_and_ringbuffer", clock_freq_hz=1_000_000),
        aicore_tasks=rows,
        scheduler_tasks=dict(
            records=[[core, seq, start - 3, end + 1, epoch] for core, _, seq, start, end, _, epoch in rows]
        ),
    )
    (tmp_path / "chip_swimlane_records.json").write_text(json.dumps(raw))
    (tmp_path / "dispatch_identity.json").write_text(json.dumps(dict(run_id=6)))
    (tmp_path / "dispatch_identity.timing.json").write_text(
        json.dumps(dict(run_id=7, chip_rank=0, owner_instance_id="owner"))
    )
    return tmp_path, sites, scope


def test_timing_joins_same_run_scopes_and_partitions_overlapping_spans(capture):
    path, sites, _ = capture
    timing = summarize_dispatch(path, sites)
    assert timing["attention_kind_us"] == {"swa": 35.0, "hca": 10.0, "csa": 15.0}
    assert timing["attention_busy_us"] == 55.0
    assert timing["device_busy_us"] == 75.0
    assert timing["in_window_idle_us"] == 15.0
    assert timing["dispatch_to_start_us"] == 18.0
    assert timing["dispatch_to_start_status"] == "observed"


def test_device_report_excludes_rank_with_lost_attention_records(capture):
    from examples.dfx.report_dplb_device import analyze_case

    path, sites, scope = capture
    case = path / "on"
    invocation = DispatchInvocation("case:7", 7, 1, 4).as_profile_args()
    step = case / "device/step-7-4"
    source = step / "source"
    source.mkdir(parents=True)
    shutil.copy2(path / "decode.cpp", source)
    (step / "invocation.json").write_text(json.dumps(invocation))
    for rank in (0, 1):
        dispatch = step / f"rank{rank}/d0"
        (dispatch / "scope_stats").mkdir(parents=True)
        shutil.copy2(scope, dispatch / "scope_stats")
        shutil.copy2(path / "chip_swimlane_records.json", dispatch)
        (dispatch / "dispatch_program.timing.json").write_text(json.dumps({"program": "decode"}))
        (dispatch / "dispatch_identity.timing.json").write_text(json.dumps(
            {"run_id": 7, "chip_rank": rank, "owner_instance_id": "owner"},
        ))
    profile = case / "profile/dplb/window"
    profile.mkdir(parents=True)
    (profile / "engine.manifest.json").write_text(json.dumps({"capture_id": "window", "complete": True}))
    (case / "profile/trace.json").write_text(json.dumps({"traceEvents": [
        {"name": "dspark_decode_one_l2.worker_submit", "args": invocation},
    ]}))
    plan = dict(event="step_plan", capture_id="window", stage="decode", **invocation, groups=[
        dict(group_id=rank, tp_ranks=[rank], participating_request_ids=[f"req-{rank}"],
             participating_logical_tokens=1)
        for rank in (0, 1)
    ])
    prepared = dict(phase="decode", status="observed", group_rows=[
        dict(group_id=rank, valid_rows=1) for rank in (0, 1)
    ])
    outcome = dict(event="step_outcome", capture_id="window", prepared_work=prepared, **invocation)
    (profile / "engine.jsonl").write_text("\n".join(map(json.dumps, (plan, outcome))))
    assert analyze_case(case)["steps"][0]["slowest_group"] is not None

    dispatch = step / "rank1/d0"
    raw_path = dispatch / "chip_swimlane_records.json"
    raw = json.loads(raw_path.read_text())
    raw["aicore_tasks"].pop(4)
    raw["metadata"]["collection"] = {"not_received_buffers": 1}
    raw_path.write_text(json.dumps(raw))

    timing = summarize_dispatch(dispatch, sites)
    assert timing["record_coverage"] == "partial"
    assert timing["incomplete_collection_fields"] == ["not_received_buffers"]
    assert timing["attention_kind_us"] == {"swa": None, "hca": None, "csa": None}
    report = analyze_case(case)["steps"][0]
    assert report["groups"][0]["attention_max_rank_us"] == 55.0
    assert report["groups"][1]["attention_kind_max_rank_us"]["hca"] is None
    assert report["slowest_group"] is None
    assert report["device_error"] == "incomplete device records for ranks [1]"


def test_other_run_or_dropped_scope_is_unavailable(capture):
    path, sites, scope = capture
    original = scope.read_text()
    for broken in (
        original.replace('"run_epoch": 7', '"run_epoch": 6', 1),
        original.replace('"dropped": 0', '"dropped": 1', 1),
    ):
        scope.write_text(broken)
        timing = summarize_dispatch(path, sites)
        assert timing["scope_error"]
        assert timing["attention_kind_us"] == {"swa": None, "hca": None, "csa": None}
        assert timing["device_busy_us"] == 75.0


def test_v41_dspark_worker_span_uses_current_serving_invocation(monkeypatch):
    from pypto_serving.config.types import DecodeResult
    from pypto_serving.model.deepseek_v41 import npu_runner
    from pypto_serving.model.deepseek_v41.npu_executor import DeepSeekV41PyptoExecutor

    spans = []

    def span(name, **kwargs):
        if name == "v41.worker.run":
            spans.append(kwargs.get("args"))
        return nullcontext()

    monkeypatch.setattr(npu_runner, "profile_span", span)
    resource = npu_runner.V41ResidentResources.__new__(npu_runner.V41ResidentResources)
    resource.closed = resource.failed = False
    resource.dspark_programs = {"decode": SimpleNamespace(compiled=object())}
    resource.dspark_param_names = {"decode": ()}
    resource.dspark_buffers = resource.run_config = None
    resource.worker = SimpleNamespace(run=lambda *args, **kwargs: None)

    def dispatch(*args, **kwargs):
        resource.dispatch_dspark("decode", {})
        return DecodeResult(hidden_states=None, logits=None, accepted_token_ids=[[7]])

    resource.run_dspark_decode = dispatch
    runner = npu_runner.V41ModelRunner.__new__(npu_runner.V41ModelRunner)
    runner._lock = RLock()
    runner.resources = resource
    runner.runtime = SimpleNamespace(num_speculative_tokens=5)
    runner.bindings = SimpleNamespace(wait=lambda resources: None)
    ledger = SimpleNamespace(
        pending=SimpleNamespace(requests=[SimpleNamespace(request_id="live")]),
        commit=lambda *args, **kwargs: None,
    )
    runner._request_ledger = lambda: ledger
    executor = DeepSeekV41PyptoExecutor()
    executor.runners["model"] = runner
    invocation = DispatchInvocation("case:9", 9, 1, 5)
    batch = SimpleNamespace(invocation=invocation, dspark_stages={"request_ids": ["live"], "stages": []})
    executor.run_dspark_decode_batch(batch)
    resource.dispatch_dspark("decode", {})
    assert spans == [invocation.as_profile_args(), None]


def test_l3_submit_retains_its_invocation_if_next_step_is_prepared_during_submit():
    launch = DispatchInvocation("case:9", 9, 1, 5)
    next_launch = DispatchInvocation("case:10", 10, 0, 4)

    class Runner(L3DispatchMixin):
        _l3_run_config = None

        def _shared_l3_worker(self):
            return self

        def submit(self, compiled, *, config):
            self.set_invocation_context(next_launch)
            return object()

    runner = Runner()
    runner.set_invocation_context(launch)
    spec = SimpleNamespace(
        name="decode", compiled=object(), dispatch_args=(), block_dim=None, aicpu_thread_num=4
    )
    pending = runner._submit_l3(spec)
    assert pending.invocation == launch
    assert pending.profile_args["invocation_id"] == launch.invocation_id


@pytest.mark.parametrize("capture_enabled", [False, True])
def test_decode_retains_finished_device_records_before_reusing_runtime_output(tmp_path, capture_enabled):
    from pypto_serving.model.deepseek_dspark.npu_runner import DSparkModelRunner

    runtime_dir = tmp_path / "runtime"
    dispatch_dir = runtime_dir / "dfx_outputs" / "rank0" / "d0"
    source = dispatch_dir / "chip_swimlane_records.json"
    capture_root = tmp_path / "capture"
    invocation = DispatchInvocation("case:9", 9, 1, 5)

    def finish_dispatch():
        dispatch_dir.mkdir(parents=True)
        source.write_text('{"kernel": "completed"}\n')

    runner = DSparkModelRunner.__new__(DSparkModelRunner)
    runner._compiled = SimpleNamespace(decode=SimpleNamespace(compiled=SimpleNamespace(output_dir=runtime_dir)))
    runner._decode_task_args = {1: SimpleNamespace(names=(), tensors={"sampled_ids": object()})}
    runner._decode_run_config = None
    runner._dplb_device_capture_dir = capture_root if capture_enabled else None
    runner._has_token_masks = lambda batch: False
    runner._grammar_dispatch_args = lambda args, names, constrained: args
    runner._submit_l3 = lambda *args, **kwargs: PendingL3Dispatch(
        None, SimpleNamespace(result=finish_dispatch), (), "decode", invocation=invocation,
    )
    runner._track_pending_decode_dispatch = lambda slot, dispatch: None
    runner.describe_prepared_work = lambda batch, inputs: {"valid_rows": 1}
    batch = SimpleNamespace(request_ids=["req"], invocation=invocation)
    inputs = SimpleNamespace(dispatch_args=(), buffer_slot=1)

    pending = runner._launch_fused_decode(batch, inputs)
    if not capture_enabled:
        assert not source.exists()
        assert not capture_root.exists()
        return

    saved = capture_root / "step-9-5"
    assert (saved / "rank0" / "d0" / source.name).is_file()
    # Reclaim can wait again without re-running the handle or modifying the snapshot.
    pending.dispatch.wait()
    source.write_text('{"kernel": "next dispatch"}\n')
    assert json.loads((saved / "rank0" / "d0" / source.name).read_text()) == {"kernel": "completed"}
    assert json.loads((saved / "invocation.json").read_text()) == {
        **invocation.as_profile_args(), "prepared_decode": {"valid_rows": 1},
    }


def test_raw_capture_executes_mutable_decode_once(monkeypatch):
    from pypto.runtime import distributed_runner

    diagnostic_config = object()
    usual_config = object()
    actions = []

    def ordinary_pass(dc, config, dfx_base, run_pass):
        run_pass("graph")
        run_pass("timing")

    def make_config(dc, config, *, dfx_base, co_enable_swimlane_dep_gen):
        assert not co_enable_swimlane_dep_gen
        return "raw timing"

    monkeypatch.setattr(distributed_runner, "_run_l3_swimlane_two_pass", ordinary_pass)
    monkeypatch.setattr(distributed_runner, "_make_call_config", make_config)
    monkeypatch.setattr(distributed_runner, "_collect_program_swimlane", lambda _: actions.append("convert"))
    enable_single_pass_capture(diagnostic_config)

    for config in (diagnostic_config, usual_config):
        distributed_runner._run_l3_swimlane_two_pass(None, config, None, actions.append)
        distributed_runner._collect_program_swimlane(None)

    assert actions == ["raw timing", "graph", "timing", "convert"]
