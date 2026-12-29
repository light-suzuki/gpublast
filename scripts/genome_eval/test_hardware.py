"""Pure tests: no CUDA library, management program, or GPUBLAST process."""
from contextlib import redirect_stderr, redirect_stdout
import ctypes as ct
from io import StringIO
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import hardware as hw


def clock(*durations):
    tick = 100
    for duration in durations:
        yield tick
        tick += duration
        yield tick


class Driver:
    """Supply ctypes output parameters without loading a native device library."""

    def __init__(self, fail=None, free=257 * hw.MIB):
        self.fail = fail
        self.free = free
        self.calls = []
        self.sizes = []
        for name in hw.API:
            def invoke(*args, function=name):
                return self.dispatch(function, args)
            setattr(self, name, invoke)

    def dispatch(self, name, args):
        self.calls.append(name)
        if self.fail == name:
            return 2
        if name == "cuDeviceGet":
            assert args[1] == 0
            args[0]._obj.value = 0
        elif name == "cuDevicePrimaryCtxRetain":
            args[0]._obj.value = 123
        elif name == "cuDeviceGetName":
            args[0].value = b"Example GPU"
        elif name == "cuDriverGetVersion":
            args[0]._obj.value = 12080
        elif name == "cuDeviceGetAttribute":
            args[0]._obj.value = {75: 8, 76: 9}[args[1]]
        elif name == "cuMemGetInfo_v2":
            args[0]._obj.value = self.free
            args[1]._obj.value = 12 * 1024 * hw.MIB
        elif name == "cuMemAlloc_v2":
            args[0]._obj.value = 2**38
        elif name == "cuMemcpyHtoD_v2":
            assert args[0].value == 2**38 and args[1][0] == b"Z"
            self.sizes.append(args[2])
        elif name == "cuDeviceGetPCIBusId":
            args[0].value = b"0000:0a:01.0"
        return 0


class Hardware(unittest.TestCase):
    def setUp(self):
        driver = patch.object(hw, "load_driver", return_value=Driver())
        self.load = driver.start()
        self.addCleanup(driver.stop)
        which = patch.object(hw.shutil, "which", return_value="mock-smi")
        which.start()
        self.addCleanup(which.stop)
        smi = patch.object(hw.subprocess, "check_output", return_value="")
        self.smi = smi.start()
        self.addCleanup(smi.stop)

    def test_native_library_selection_uses_only_mock_loaders(self):
        with patch.object(hw.sys, "platform", "win32"), patch.object(ct, "WinDLL", create=True) as win:
            real_load_driver()
            win.assert_called_once_with("nvcuda.dll", winmode=0x800)
        with patch.object(hw.sys, "platform", "linux"), patch.object(ct, "CDLL", side_effect=[OSError(), "wsl"]) as lib:
            self.assertEqual(real_load_driver(), "wsl")
            self.assertEqual([c.args[0] for c in lib.call_args_list], ["libcuda.so.1", "/usr/lib/wsl/lib/libcuda.so.1"])

    @staticmethod
    def bundle(root):
        (root / "gp").mkdir()
        files = {}
        for i, name in enumerate(("manifest.json", "sequences.2bit", "ambiguity.bitset", "lowercase.bitset")):
            path = root / "gp" / name
            size = hw.MIB + 1 if i == 1 else 5
            path.write_bytes(b"x" * size)
            files["gp/" + name] = {"size": size}
        files["unrelated/index.mmi"] = {"size": 99}
        (root / "bundle.json").write_text(json.dumps({"files": files}), encoding="utf-8")
        output = root / "probe.json"
        return ["--bundle", str(root), "--output", str(output)], output

    def test_report_uses_completed_copies_and_real_files(self):
        self.smi.return_value = ("00000000:01:00.0, 111.22, 1, 2, 8, 16\n"
                                 "00000000:0A:01.0, 555.66.7, 3, 4, 16, 16\n")
        times = clock(2_000_000, 999_999, *(hw.MIB // k for k in [1, 4, 8, 2, 8, 16, 16]),
                      3_000_000, 1_000_000, 2_000_000)
        with tempfile.TemporaryDirectory() as tmp, patch.object(hw.time, "perf_counter_ns", side_effect=times):
            argv, output = self.bundle(Path(tmp))
            with redirect_stderr(StringIO()) as stderr, redirect_stdout(StringIO()) as stdout:
                self.assertEqual(hw.main(argv), 0)
            text = output.read_text(encoding="utf-8")
            self.assertNotIn("0A:01", text)
            self.assertNotIn(Path(tmp).name, text)
            self.assertNotIn(Path(tmp).name, stderr.getvalue())
            data = json.loads(text)
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["name"], "Example GPU")
        self.assertEqual(data["total_bytes"], 12 * 1024 * hw.MIB)
        self.assertEqual(data["free_bytes"], 257 * hw.MIB)
        self.assertEqual(data["compute_capability"], "8.9")
        self.assertEqual(data["driver_version"], 12080)
        self.assertEqual(data["nvidia_driver_version"], "555.66.7")
        self.assertEqual(data["pcie_link"]["gen_current"], 3)
        self.assertEqual(data["init_ms"], 2)
        self.assertEqual(data["h2d_samples_gbps"], [1, 4, 8, 2, 8, 16, 16])
        self.assertEqual(data["h2d_gbps"], 8)
        self.assertEqual(data["db_bytes"], hw.MIB + 16)
        self.assertEqual(data["db_read_samples_ms"], [3, 1, 2])
        self.assertEqual(data["db_read_ms"], 2)
        self.assertAlmostEqual(data["db_read_gbps"], (hw.MIB + 16) / 2_000_000)
        self.assertIn("cache", data["db_read_note"])
        # Only packed + ambiguity are resident by default, unlike the sequential read test.
        self.assertEqual(data["search_vram"], dict(
            scan_tile=4_194_304, packed_bytes=hw.MIB + 1, ambiguity_bytes=5,
            database_bytes=hw.MIB + 6, scratch_bytes=64 * hw.MIB + 4,
            gapped_auto_traceback_bytes=1024 * hw.MIB,
            ungapped_lower_bound_bytes=65 * hw.MIB + 10,
            gapped_auto_lower_bound_bytes=1089 * hw.MIB + 10,
        ))
        self.assertEqual(stdout.getvalue(), "")
        for field in (
            "Example GPU", "257.0 MiB free / 12288.0 MiB total",
            "PCIe after transfer Gen3 x16 (reported max Gen4 x16)", "Pageable H2D median 8.00 GB/s",
            "Reference 1.0 MiB (packed + ambiguity)", "scratch 64.0 MiB", "traceback 1024 MiB",
            "ungapped 65.0 MiB", "gapped auto DP 1089.0 MiB", "Query buffers, CUDA context",
        ):
            self.assertIn(field, stderr.getvalue())
        driver = self.load.return_value
        self.assertEqual(driver.sizes, [hw.MIB] * 8)
        self.assertEqual(driver.calls.count("cuCtxSynchronize"), 8)
        self.assertEqual(driver.calls[-3:], ["cuMemFree_v2", "cuCtxPopCurrent_v2", "cuDevicePrimaryCtxRelease_v2"])

    def test_missing_management_does_not_hide_transfer_or_vram_summary(self):
        self.smi.side_effect = FileNotFoundError()
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(StringIO()) as stderr:
            argv, output = self.bundle(Path(tmp))
            self.assertEqual(hw.main(argv), 0)
            self.assertIsNone(json.loads(output.read_text(encoding="utf-8"))["pcie_link"])
        self.assertIn("PCIe unavailable", stderr.getvalue())
        self.assertIn("Pageable H2D median", stderr.getvalue())
        self.assertIn("Search VRAM lower bound", stderr.getvalue())

    def test_partial_pcie_cannot_inherit_maximum(self):
        self.assertEqual(hw.pci_summary(dict(gen_max=4, width_max=16)),
                         "PCIe after transfer unavailable (reported max Gen4 x16)")
        self.assertEqual(hw.pci_summary(dict(gen_current=3, width_max=8)),
                         "PCIe after transfer Gen3 width unavailable (reported max generation unavailable x8)")

    def test_memory_cap_and_reserve(self):
        self.assertEqual(hw.transfer_size(24 * 1024 * hw.MIB), 64 * hw.MIB)
        self.assertEqual(hw.transfer_size(320 * hw.MIB), 40 * hw.MIB)
        self.assertEqual(hw.transfer_size(257 * hw.MIB), hw.MIB)
        self.load.return_value = Driver(free=256 * hw.MIB)
        with self.assertRaisesRegex(hw.ProbeError, "insufficient"):
            hw.measure_cuda()
        self.assertNotIn("cuMemAlloc_v2", self.load.return_value.calls)
        self.assertEqual(self.load.return_value.calls[-2:], ["cuCtxPopCurrent_v2", "cuDevicePrimaryCtxRelease_v2"])
        self.smi.assert_not_called()

    def test_cleanup_only_releases_acquired_resources(self):
        cleanup = ["cuMemFree_v2", "cuCtxPopCurrent_v2", "cuDevicePrimaryCtxRelease_v2"]
        for failure, expected in (
            ("cuInit", []), ("cuDevicePrimaryCtxRetain", []),
            ("cuCtxPushCurrent_v2", cleanup[2:]), ("cuMemAlloc_v2", cleanup[1:]),
            ("cuMemcpyHtoD_v2", cleanup), ("cuCtxSynchronize", cleanup),
            ("cuMemFree_v2", cleanup), ("cuCtxPopCurrent_v2", cleanup),
        ):
            with self.subTest(failure=failure):
                self.load.return_value = Driver(fail=failure)
                with self.assertRaisesRegex(hw.ProbeError, failure):
                    hw.measure_cuda()
                self.assertEqual([c for c in self.load.return_value.calls if c in cleanup], expected)
        self.smi.assert_not_called()

    def test_missing_bus_query_or_unavailable_management_is_optional(self):
        self.load.return_value = Driver(fail="cuDeviceGetPCIBusId")
        self.assertIsNone(hw.measure_cuda()["pcie_link"])
        self.smi.assert_not_called()
        self.smi.side_effect = subprocess.TimeoutExpired("mock", 5)
        self.assertEqual(hw.pci_details("0000:0a:01.0"), (None, None))
        self.smi.side_effect = None
        self.smi.return_value = "0000:0a:01.0, 555.66, N/A, N/A, N/A, N/A\n"
        self.assertEqual(hw.pci_details("0000:0a:01.0"), ("555.66", None))
        self.smi.return_value *= 2
        self.assertEqual(hw.pci_details("0000:0a:01.0"), (None, None))

    def test_missing_driver_has_redacted_error_and_nonzero_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv, output = self.bundle(Path(tmp))
            self.load.side_effect = OSError(tmp + "/GPU-private-identifier")
            with redirect_stderr(StringIO()) as stderr:
                self.assertEqual(hw.main(argv), 1)
            self.assertEqual(stderr.getvalue(), "")
            data = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(data["status"], "error")
            self.assertEqual(data["error"], "OSError")
            for key in ("name", "total_bytes", "free_bytes", "driver_version", "h2d_gbps"):
                self.assertIsNone(data[key])
            self.assertNotIn("private-identifier", str(data))
        self.smi.assert_not_called()

    def test_failed_read_does_not_publish_partial_calibration(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(hw, "measure_database", side_effect=OSError()):
            argv, output = self.bundle(Path(tmp))
            self.assertEqual(hw.main(argv), 1)
            data = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(data["status"], "error")
            self.assertIsNone(data["h2d_gbps"])
            self.assertIsNone(data["free_bytes"])

    def test_unexpected_device_identifier_is_not_reported(self):
        def identifier(buffer, size, dev):
            buffer.value = b"GPU-12345678-0000-0000-0000-123456789abc"
            return 0

        self.load.return_value.cuDeviceGetName = identifier
        with tempfile.TemporaryDirectory() as tmp:
            argv, output = self.bundle(Path(tmp))
            self.assertEqual(hw.main(argv), 1)
            self.assertNotIn("12345678", output.read_text(encoding="utf-8"))
        self.smi.assert_not_called()

    def test_wrong_file_size_stops_before_driver_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv, output = self.bundle(root)
            (root / "gp/ambiguity.bitset").write_bytes(b"")
            self.assertEqual(hw.main(argv), 1)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["status"], "error")
        self.load.assert_not_called()
        self.smi.assert_not_called()


real_load_driver = hw.load_driver


if __name__ == "__main__":
    unittest.main()
