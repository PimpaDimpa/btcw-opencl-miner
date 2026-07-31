from pathlib import Path

root = Path(__file__).resolve().parents[1]
source = (root / "opencl_miner_linux.cpp").read_text(encoding="utf-8")

for token in [
    "autotune_profiles.conf", "--retune", "--tune-only", "autotune_device",
    "load_tune_profiles", "save_tune_profiles", "probe.benchmark()",
    "{524288, 1048576, 2097152}", "{32, 64, 128, 256}",
    "{1, 2, 4}", "{8, 9}",
]:
    assert token in source, f"missing source token: {token}"

assert source.index("if (tune_only)") < source.index("shared = map_shared_memory(shm_fd)")
assert "manual && (retune || tune_only)" in source
assert "selected_profiles.at(profile_key(devices[id - 1]))" in source
print("PASS: Stage5A autotune profile, CLI, candidate matrix and tune-only flow")
