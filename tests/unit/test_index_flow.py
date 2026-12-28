"""No torch in the console. Exercise scheduling and capability checks with a stub CUDA stream."""

import importlib.util
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "src/momo_tts/engines/index_tts/flow.py"


@pytest.fixture
def flow(monkeypatch):
    gpu = SimpleNamespace(
        is_current_stream_capturing=lambda: False,
        mem_get_info=lambda: (2**31, 2**33),
        Stream=Mock(),
        current_stream=Mock(),
        stream=lambda _: nullcontext(),
        CUDAGraph=Mock(),
    )
    torch = SimpleNamespace(nn=SimpleNamespace(Module=object), cuda=gpu, is_grad_enabled=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", torch)
    name = "momo_tts.engines.index_tts.isolated_flow"
    spec = importlib.util.spec_from_file_location(name, SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def step(flow):
    unit = flow.FlowStep(Mock())
    unit.training = False
    return unit


def utterance(frames=700):
    condition = SimpleNamespace(ndim=3, is_cuda=True, size=(1, frames, 512).__getitem__)
    return condition, object(), object(), object(), None, 25


@pytest.mark.parametrize(
    "case", ["off", "training", "long", "cpu", "short", "parent", "memory", "steps", "f0", "grad"]
)
def test_unsupported_solve_never_starts_capture(flow, step, case):
    args = list(utterance())
    infer = Mock()
    gpu = flow.torch.cuda
    if case == "off":
        step.enabled = False
    elif case == "training":
        step.training = True
    elif case == "long":
        args = list(utterance(flow.MAX_FRAMES + 1))
    elif case == "cpu":
        args[0].is_cuda = False
    elif case == "short":
        args.pop()
    elif case == "parent":
        gpu.is_current_stream_capturing = lambda: True
    elif case == "memory":
        gpu.mem_get_info = lambda: (flow.MIN_FREE - 1, 2**32)
    elif case == "steps":
        args[5] = 10
    elif case == "f0":
        args[4] = object()
    else:
        flow.torch.is_grad_enabled = lambda: True
    assert step.solve(infer, *args) is infer.return_value
    infer.assert_called_once_with(*args)
    gpu.Stream.assert_not_called()
    gpu.CUDAGraph.assert_not_called()


def test_failure_to_create_stream_falls_back_once(flow, step):
    flow.torch.cuda.Stream.side_effect = RuntimeError("no stream")
    inference = Mock()
    step.solve(inference, *utterance())
    assert not step.enabled
    step.solve(inference, *utterance())
    assert inference.call_count == 2
    flow.torch.cuda.Stream.assert_called_once()


def test_failure_in_solver_propagates_without_resampling(flow, step):
    def broken(*_):
        assert step.active
        step.inputs = (object(),)
        raise RuntimeError("compute error")

    inference = Mock(side_effect=broken)
    with pytest.raises(RuntimeError, match="compute error"):
        step.solve(inference, *utterance())
    assert not step.active and step.inputs is None
    assert inference.call_count == 1
    flow.torch.cuda.current_stream.return_value.wait_stream.assert_called_once_with(step.stream)


def tensors():
    return tuple(Mock(shape=(1, 18), dtype="f32") for _ in range(6))


def test_replay_uses_new_tensors_and_returns_non_aliasing_outputs(flow, step):
    first, second = tensors(), tensors()
    for item in first + second:
        item.clone.return_value.shape = item.shape
        item.clone.return_value.dtype = item.dtype
    graph1, graph2 = Mock(), Mock()
    flow.torch.cuda.CUDAGraph.side_effect = [graph1, graph2]
    saves = []

    def solve(*_):
        assert step.active and step.warmup == 2 and step.inputs is None
        for _ in range(2):
            step.forward(*first)
        step.forward(*first)
        result = step.forward(*second)
        saves.append(step.inputs)
        assert result is not step.output
        return result

    for _ in range(2):
        answer = step.solve(solve, *utterance())
        assert not step.active and step.output is None and step.inputs is None
    assert step.estimator.call_count == 6
    assert graph1.replay.call_count == graph2.replay.call_count == 2
    graph1.capture_begin.assert_called_once_with(pool=None)
    graph2.capture_begin.assert_called_once_with(pool=graph1.pool.return_value)
    assert all(a is not b for a, b in zip(saves[0], first, strict=True))
    for i, x in enumerate(saves[0]):
        x.copy_.assert_called_with(second[i])
    assert answer.record_stream.call_count == 2
    flow.torch.cuda.Stream.assert_called_once()


@pytest.mark.parametrize("stage", ["capture_begin", "capture_end", "replay"])
def test_graph_failure_continues_current_step_without_restarting_solver(flow, step, stage):
    graph = flow.torch.cuda.CUDAGraph.return_value
    getattr(graph, stage).side_effect = RuntimeError("incompatible capture")
    args = tensors()

    def solve(*_):
        step.warmup = 0
        return step.forward(*args)

    inference = Mock(side_effect=solve)
    assert step.solve(inference, *utterance()) is step.estimator.return_value
    step.estimator.assert_called_with(*args)
    assert inference.call_count == 1 and not step.enabled and not step.active
    assert step.owner is None and step.inputs is None
    if stage != "capture_begin":
        graph.capture_end.assert_called_once_with()


def test_new_shape_stops_replaying_before_any_stale_output(flow, step):
    step.active = True
    step.warmup = 0
    step.inputs = tensors()
    step.owner = Mock()
    altered = tensors()
    altered[1].shape = (1, 19)
    step.forward(*altered)
    assert not step.active
    step.owner.replay.assert_not_called()
    step.estimator.assert_called_once_with(*altered)


def test_only_unmodified_pinned_classes_are_eligible(flow, tmp_path, monkeypatch):
    prefix = "indextts.s2mel.modules."
    for k in flow._SOURCES:
        module = SimpleNamespace(__file__=str(tmp_path / k))
        (tmp_path / k).write_text(k)
        monkeypatch.setitem(sys.modules, prefix + k, module)

    class CFM:
        pass

    class DiT:
        pass

    sys.modules[prefix + "flow_matching"].CFM = CFM
    sys.modules[prefix + "diffusion_transformer"].DiT = DiT
    solver = CFM()
    solver.estimator = DiT()
    assert not flow.supports(solver)
    monkeypatch.setattr(flow, "sha256", lambda path: flow._SOURCES[path.read_text()])
    assert flow.supports(solver)
    assert not flow.supports(SimpleNamespace(estimator=DiT()))
    solver.estimator = SimpleNamespace()
    assert not flow.supports(solver)
    solver.estimator = DiT()
    (tmp_path / "wavenet").unlink()
    assert not flow.supports(solver)
