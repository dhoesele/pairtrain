import io
import json
import logging
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pairtrain.cli import main
from pairtrain.data import Report
from pairtrain.hardware import _limits, system_info
from pairtrain.memory import MIB, check_memory, measure_cuda, parameters
from pairtrain.settings import resolve
from pairtrain.training import BestCheckpoint, prepare_plan, training_log


def machine(ram=24 * 1024, vram=12 * 1024):
    return {
        "cpu": {"physical_cores": 4, "logical_cpus": 8, "available_cpus": 6},
        "ram": {
            "total_bytes": 32 << 30,
            "available_bytes": ram * MIB,
            "limit_bytes": 32 << 30,
            "usable_bytes": ram * MIB,
        },
        "gpus": [
            {
                "name": "GPU 0",
                "cuda_index": 0,
                "free_bytes": vram * MIB,
                "total_bytes": 16 << 30,
            },
            {
                "name": "GPU 1",
                "cuda_index": 1,
                "free_bytes": 24 << 30,
                "total_bytes": 32 << 30,
            },
        ],
    }


class HardwareTests(unittest.TestCase):
    def test_inventory_all_visible_devices(self):
        torch = Mock()
        torch.version.hip = None
        torch.cuda.device_count.return_value = 2
        torch.cuda.mem_get_info.side_effect = [(120, 400), (500, 600)]
        torch.cuda.get_device_name.side_effect = ["first", "second"]
        with patch("pairtrain.hardware._other_gpus", return_value=[]):
            info = system_info(torch)
        self.assertEqual(
            info["gpus"],
            [
                {
                    "name": "first",
                    "cuda_index": 0,
                    "free_bytes": 120,
                    "total_bytes": 400,
                },
                {
                    "name": "second",
                    "cuda_index": 1,
                    "free_bytes": 500,
                    "total_bytes": 600,
                },
            ],
        )
        self.assertGreater(info["cpu"]["available_cpus"], 0)
        self.assertGreaterEqual(info["ram"]["total_bytes"], info["ram"]["usable_bytes"])

    def test_parent_cgroup_constrains_ram(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "group/child").mkdir(parents=True)
            (root / "group/memory.max").write_text("1000")
            (root / "group/memory.current").write_text("850")
            (root / "group/child/memory.max").write_text("max")
            self.assertEqual(list(_limits(root, "0::/group/child")), [(1000, 150)])

    def test_cli_reports_system(self):
        out, err = io.StringIO(), io.StringIO()
        with (
            patch("pairtrain.cli.inventory", return_value=machine()),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            self.assertEqual(main(["system"]), 0)
        self.assertEqual(json.loads(out.getvalue()), machine())
        self.assertIn("4 physical cores", err.getvalue())
        self.assertIn("12.00 GiB free", err.getvalue())


class MemoryTests(unittest.TestCase):
    def test_cpu_ignores_vram_and_charges_the_full_training_state(self):
        plan = resolve("demo", 16, {})
        plan["pieces"] = 40
        check_memory(plan, machine(vram=0), "cpu")
        self.assertEqual(parameters(plan["model"], 40), 118249)
        self.assertEqual(set(plan["memory"]), {"RAM"})
        cost = plan["memory"]["RAM"]
        self.assertEqual(
            cost["components_bytes"]["weights, gradients and AdamW moments"],
            16 * 118249,
        )
        self.assertEqual(cost["required_bytes"], sum(cost["components_bytes"].values()))
        self.assertTrue(cost["fits"])

    def test_combined_refusal_and_calculations(self):
        plan = resolve("auto", 400_000_000, {})
        info = machine(ram=256, vram=512)
        with self.assertRaises(ValueError) as caught:
            check_memory(plan, info, "cuda")
        self.assertEqual(plan["preset"], "large")
        message = str(caught.exception)
        for label in [
            "Insufficient RAM and VRAM",
            "AdamW",
            "attention",
            "15%",
            "GPU 0",
            "RAM shortfall",
            "VRAM shortfall",
            "512.00 MiB",
            "256.00 MiB",
        ]:
            self.assertIn(label, message)
        for cost in plan["memory"].values():
            self.assertFalse(cost["fits"])
            self.assertEqual(cost["budget_bytes"], cost["available_bytes"] * 85 // 100)
            self.assertEqual(
                cost["shortfall_bytes"], cost["required_bytes"] - cost["budget_bytes"]
            )
            self.assertIn(f"{cost['shortfall_bytes']:,} bytes", message)

    def test_vram_on_selected_gpu_only_and_no_changes_to_preset(self):
        plan = resolve("auto", 200, {}, preset="small")
        with self.assertRaisesRegex(ValueError, "Insufficient VRAM"):
            check_memory(plan, machine(vram=250), "cuda")
        self.assertTrue(plan["memory"]["RAM"]["fits"])
        self.assertEqual(plan["training"]["batch_tokens"], 2048)
        self.assertEqual(plan["model"]["encoder_layers"], 6)
        info = machine()
        info["gpus"][0]["cuda_index"] = None
        with self.assertRaisesRegex(ValueError, "CUDA unavailable"):
            check_memory(plan, info, "cuda")

    def test_gpu_too_little_host_ram(self):
        plan = resolve("auto", 200, {}, preset="tiny")
        info = machine()
        info["ram"]["usable_bytes"] = 200 * MIB
        with self.assertRaisesRegex(ValueError, "Insufficient RAM") as caught:
            check_memory(plan, info, "cuda")
        self.assertIn("process memory limit", str(caught.exception))
        self.assertTrue(plan["memory"]["VRAM"]["fits"])

    def test_trial_budget_boundary_and_memory_cleanup(self):
        plan = resolve("demo", 100, {})
        info = machine(vram=1000)
        check_memory(plan, info, "cuda")
        cuda = Mock()
        cuda.max_memory_reserved.return_value = 850 * MIB
        cuda.mem_get_info.return_value = (800 * MIB, 16 << 30)
        probe = Mock()
        peak = measure_cuda(plan, cuda, probe)
        probe.assert_called_once_with()
        cuda.synchronize.assert_called_once_with(0)
        self.assertEqual(cuda.empty_cache.call_count, 2)
        check_memory(plan, info, "cuda", peak)
        with self.assertRaisesRegex(ValueError, "measured peak") as caught:
            check_memory(plan, info, "cuda", peak + 1)
        self.assertIn("(1 byte)", str(caught.exception))

    def test_trial_oom_is_actionable_and_unrelated_errors_surface(self):
        class OOM(RuntimeError):
            pass

        plan = resolve("demo", 16, {})
        check_memory(plan, machine(), "cuda")
        cuda = Mock(OutOfMemoryError=OOM)
        cuda.max_memory_reserved.return_value = 100 * MIB
        for error in (OOM("allocation failed"), RuntimeError("CUDA out of memory")):
            with self.assertRaisesRegex(ValueError, "VRAM budget") as caught:
                measure_cuda(plan, cuda, Mock(side_effect=error))
            self.assertIn("100.00 MiB", str(caught.exception))
        with self.assertRaisesRegex(RuntimeError, "unrelated"):
            measure_cuda(plan, cuda, Mock(side_effect=RuntimeError("unrelated")))

    def test_plan_only_refuses_excess_memory(self):
        out, err = io.StringIO(), io.StringIO()
        data = Path(__file__).resolve().parents[1] / "examples"
        with (
            patch("pairtrain.cli.system_info", return_value=machine(ram=64)),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            status = main(
                [
                    "train",
                    str(data / "tiny.en"),
                    str(data / "tiny.de"),
                    "--preset",
                    "normal",
                    "--plan-only",
                ]
            )
        self.assertEqual(status, 2)
        self.assertFalse(out.getvalue())
        self.assertIn("RAM shortfall", err.getvalue())

    def test_training_gate_blocks_before_and_after_cuda_probe(self):
        args = SimpleNamespace(threads=4, device="cuda")
        for before, after, peak, expected_trials in (
            (32, 32, 0, 0),
            (4096, 1024, 1000, 1),
            (4096, 4096, 3800, 1),
        ):
            with (
                self.subTest(before=before, after=after, peak=peak),
                tempfile.TemporaryDirectory() as tmp,
            ):
                root = Path(tmp)
                plan = resolve("demo", 10, {})
                torch = Mock()
                torch.cuda.max_memory_reserved.return_value = peak * MIB
                torch.cuda.mem_get_info.return_value = before * MIB, 16 << 30
                with (
                    patch("pairtrain.training.prepare", return_value=(plan, object())),
                    patch("pairtrain.training.trial") as probe,
                    redirect_stderr(io.StringIO()),
                    patch(
                        "pairtrain.training.system_info",
                        side_effect=[machine(vram=before), machine(vram=after)],
                    ),
                    self.assertRaisesRegex(ValueError, "VRAM shortfall"),
                ):
                    prepare_plan(None, None, Report(), args, {}, root, None, torch)
                self.assertEqual(probe.call_count, expected_trials)
                self.assertFalse(
                    json.loads((root / "plan.json").read_text())["admitted"]
                )
                self.assertFalse((root / "checkpoints").exists())


class BackendTests(unittest.TestCase):
    def test_warnings_are_bounded_and_skipped_updates_are_fatal(self):
        logger = logging.getLogger("eole")
        original = logger.filters[:]
        stderr = io.StringIO()
        with redirect_stderr(stderr), training_log():
            with self.assertLogs("eole", level="INFO") as messages:
                for i in range(5000):
                    logger.warning("row %d", i)
                logger.error("other error")
                with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                    logger.warning("OOM occurred - skipping gradient update")
            self.assertEqual(len(messages.records), 2)
        self.assertIn("4,999 repeated", stderr.getvalue())
        self.assertEqual(logger.filters, original)

    def test_best_model_survives_rotation_and_later_improvement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            best = BestCheckpoint(root)
            for i, score in enumerate([8, 10, 11, 6, 9, 12], 1):
                best(SimpleNamespace(step=i, validation_perplexity=score))
                path = root / f"step_{i}"
                path.mkdir()
                (path / "config.json").write_text(str(i))
                (path / "optimizer.pt").write_text("skip")
                if i > 2:
                    (root / f"step_{i - 2}" / "config.json").unlink()
            selected, step = best.select(SimpleNamespace(step=6, checkpoint=path))
            self.assertEqual(step, 4)
            self.assertEqual((selected / "config.json").read_text(), "4")
            self.assertFalse((selected / "optimizer.pt").exists())
