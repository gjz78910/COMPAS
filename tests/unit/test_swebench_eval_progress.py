import importlib
import sys
import types


def test_official_image_eval_can_skip_slow_cleanup(monkeypatch, tmp_path):
    cleanup_calls = []

    class FakeEnv:
        def __init__(self, *args, **kwargs):
            pass

        def execute(self, *args, **kwargs):
            return {"output": "test output", "returncode": 0}

        def cleanup(self):
            cleanup_calls.append("cleanup")

    singularity_mod = types.ModuleType("minisweagent.environments.singularity")
    singularity_mod.SingularityEnvironment = FakeEnv

    monkeypatch.setitem(sys.modules, "minisweagent", types.ModuleType("minisweagent"))
    monkeypatch.setitem(sys.modules, "minisweagent.environments", types.ModuleType("minisweagent.environments"))
    monkeypatch.setitem(sys.modules, "minisweagent.environments.singularity", singularity_mod)
    monkeypatch.setitem(sys.modules, "minisweagent.run", types.ModuleType("minisweagent.run"))
    monkeypatch.setitem(sys.modules, "minisweagent.run.benchmarks", types.ModuleType("minisweagent.run.benchmarks"))
    swebench_bench_mod = types.ModuleType("minisweagent.run.benchmarks.swebench")
    swebench_bench_mod.get_swebench_docker_image_name = lambda instance: "fake:image"
    monkeypatch.setitem(sys.modules, "minisweagent.run.benchmarks.swebench", swebench_bench_mod)
    monkeypatch.setitem(sys.modules, "swebench", types.ModuleType("swebench"))
    monkeypatch.setitem(sys.modules, "swebench.harness", types.ModuleType("swebench.harness"))
    grading = types.ModuleType("swebench.harness.grading")
    grading.get_eval_report = lambda **kwargs: {"p0": {"resolved": True}}
    monkeypatch.setitem(sys.modules, "swebench.harness.grading", grading)
    monkeypatch.setitem(sys.modules, "swebench.harness.test_spec", types.ModuleType("swebench.harness.test_spec"))
    test_spec_mod = types.ModuleType("swebench.harness.test_spec.test_spec")
    test_spec_mod.make_test_spec = lambda instance: types.SimpleNamespace(eval_script="echo ok")
    monkeypatch.setitem(sys.modules, "swebench.harness.test_spec.test_spec", test_spec_mod)
    monkeypatch.setenv("SWEBENCH_OFFICIAL_IMAGE_CLEANUP", "0")

    official_eval = importlib.import_module("src.swebench_official_image_eval")

    report = official_eval._run_one_official_image(
        {"instance_id": "p0"},
        "diff --git a/a.py b/a.py\n+fix",
        tmp_path / "logs" / "p0",
        timeout=1,
        swebench_dir=str(tmp_path),
    )

    assert report == {"p0": {"resolved": True}}
    assert cleanup_calls == []
