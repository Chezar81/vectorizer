from __future__ import annotations

import logging
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from vectorizer.hardware import accel, policy, probe
from vectorizer.hardware.policy import ComputeMode, resolve_plan
from vectorizer.hardware.probe import GpuInfo, HardwareProfile
from vectorizer.raster.color import nearest_oklab


def _profile(*gpus: GpuInfo, cupy: bool = True) -> HardwareProfile:
    return HardwareProfile(8, 4, 8192, "test", gpus, cupy)


def test_cpu_preference_skips_gpu_probe(monkeypatch) -> None:
    seen = []

    def fake_probe(*, force=False, include_gpu=True):
        seen.append(include_gpu)
        return _profile(cupy=False)

    monkeypatch.setattr(policy, "probe_hardware", fake_probe)
    monkeypatch.setattr(policy, "apply_plan", lambda _plan: None)
    plan = policy.ensure_compute_plan(ComputeMode.CPU)
    assert plan.effective == ComputeMode.CPU
    assert seen == [False]


def test_unusable_cuda_falls_back_to_cpu() -> None:
    hardware = _profile(GpuInfo("NVIDIA", "cuda", 4096, False), cupy=False)
    for mode in (ComputeMode.AUTO, ComputeMode.GPU, ComputeMode.HYBRID):
        plan = resolve_plan(mode, hardware)
        assert plan.effective == ComputeMode.CPU
        assert not plan.use_gpu_raster


def test_linux_graphics_detection(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(probe.platform, "system", lambda: "Linux")
    monkeypatch.setattr(probe, "_DRM_PATH", tmp_path)
    device = tmp_path / "card0" / "device"
    device.mkdir(parents=True)
    (device / "vendor").write_text("0x1002\n", encoding="ascii")
    (device / "device").write_text("0x1234\n", encoding="ascii")
    (tmp_path / "card0-HDMI-A-1").mkdir()
    warnings = []
    gpus = probe._probe_linux_graphics(warnings)
    assert len(gpus) == 1
    assert "AMD" in gpus[0].name and not gpus[0].usable
    assert not warnings


def test_cuda_probe_tests_each_visible_device(monkeypatch) -> None:
    selected = []

    class Device:
        def __init__(self, device_id):
            self.device_id = device_id

        def __enter__(self):
            selected.append(self.device_id)
            if self.device_id == 0:
                raise RuntimeError("device unavailable")
            return self

        def __exit__(self, *_args):
            return False

    runtime = SimpleNamespace(
        is_hip=False,
        getDeviceCount=lambda: 2,
        getDeviceProperties=lambda i: {
            "name": f"GPU {i}".encode(),
            "totalGlobalMem": (i + 1) * 1024 * 1024,
        },
    )
    fake = SimpleNamespace(
        cuda=SimpleNamespace(
            runtime=runtime, Device=Device,
            get_current_stream=lambda: SimpleNamespace(synchronize=lambda: None),
        ),
        zeros=np.zeros, float32=np.float32,
    )
    monkeypatch.setitem(sys.modules, "cupy", fake)
    devices, _notes = probe._probe_cupy()
    assert selected == [0, 1]
    assert not devices[0].usable
    assert "device unavailable" in devices[0].notes
    assert devices[1].usable and devices[1].device_id == 1
    assert _profile(*devices).best_gpu == devices[1]


def test_rocm_is_not_reported_as_cuda(monkeypatch) -> None:
    fake = SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(is_hip=True)))
    monkeypatch.setitem(sys.modules, "cupy", fake)
    devices, notes = probe._probe_cupy()
    assert not devices
    assert "ROCm" in notes


def test_gpu_selection_threshold_and_colour_equivalence(monkeypatch) -> None:
    chosen = []

    def device(device_id):
        chosen.append(device_id)
        return nullcontext()

    fake = SimpleNamespace(
        cuda=SimpleNamespace(
            Device=device,
            get_current_stream=lambda: SimpleNamespace(synchronize=lambda: None),
        ),
        asarray=np.asarray, asnumpy=np.asarray, empty=np.empty, sum=np.sum,
        arange=np.arange, int16=np.int16, float32=np.float32,
    )
    monkeypatch.setitem(sys.modules, "cupy", fake)
    monkeypatch.setitem(
        sys.modules,
        "cupy.cuda.compiler",
        SimpleNamespace(CompileException=type("CompileException", (Exception,), {})),
    )
    hardware = _profile(
        GpuInfo("small", "cuda", 1024, True, device_id=0),
        GpuInfo("large", "cuda", 4096, True, device_id=1),
    )
    monkeypatch.setattr(policy, "_active", resolve_plan(ComputeMode.CPU, hardware))
    pixels = np.random.default_rng(42).random((400, 1000, 3), dtype=np.float32)
    palette = np.array([[0.1, 0.2, 0.3], [0.8, 0.7, 0.6]], dtype=np.float32)
    cpu_index, cpu_dist = nearest_oklab(pixels, palette, chroma_weight=1.3)

    monkeypatch.setattr(policy, "_active", resolve_plan(ComputeMode.AUTO, hardware))
    assert accel.nearest_oklab_accelerated(pixels[:399], palette) is None
    assert not chosen
    gpu_index, gpu_dist = nearest_oklab(pixels, palette, chroma_weight=1.3)
    assert chosen == [1]
    np.testing.assert_array_equal(gpu_index, cpu_index)
    np.testing.assert_allclose(gpu_dist, cpu_dist, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("compile_failure", [False, True])
def test_gpu_failure_falls_back_and_reports_once(monkeypatch, caplog, compile_failure) -> None:
    hardware = _profile(GpuInfo("GPU", "cuda", 4096, True, device_id=0))
    monkeypatch.setattr(policy, "_active", resolve_plan(ComputeMode.AUTO, hardware))
    compile_error = type("CompileException", (Exception,), {})

    def fail(_device_id):
        error = compile_error if compile_failure else RuntimeError
        raise error("CUDA out of memory")

    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(Device=fail)))
    monkeypatch.setitem(
        sys.modules, "cupy.cuda.compiler", SimpleNamespace(CompileException=compile_error)
    )
    pixels = np.zeros((400, 1000, 3), dtype=np.float32)
    palette = np.array([[0, 0, 0]], dtype=np.float32)
    with caplog.at_level(logging.WARNING), accel.collect_acceleration_failures() as failures:
        index, dist = nearest_oklab(pixels, palette)
        nearest_oklab(pixels, palette)
    assert np.all(index == 0) and np.all(dist == 0)
    assert len(failures) == 1 and "CUDA out of memory" in failures[0]
    assert "using CPU" in caplog.text


def test_trace_result_includes_acceleration_failures(monkeypatch) -> None:
    from PIL import Image

    from vectorizer.domain.settings import TraceSettings
    from vectorizer.svg.parse import parse_svg_document
    from vectorizer.vectorize import dispatch
    from vectorizer.vectorize.backend import TraceResult

    document = parse_svg_document(
        '<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"/>',
        backend_name="test",
    )
    result = TraceResult(document=document, elapsed_seconds=0, settings=TraceSettings(), backend_name="test")

    def trace(*_args, **_kwargs):
        accel._report_failure(RuntimeError("CUDA unavailable"))
        return result

    monkeypatch.setattr(dispatch, "_trace_prepared", trace)
    traced = dispatch.trace_prepared(Image.new("RGB", (1, 1)), TraceSettings())
    assert len(traced.warnings) == 1
    assert "CUDA unavailable" in traced.warnings[0]
