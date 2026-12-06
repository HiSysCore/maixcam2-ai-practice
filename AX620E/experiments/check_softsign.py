"""Compare the float graphs and prepare a held-out input for the board."""
from pathlib import Path

import numpy as np
from onnxruntime import InferenceSession

sessions = [InferenceSession(name + ".onnx", providers=["CPUExecutionProvider"])
            for name in ("softsign", "lowered")]
rng = np.random.default_rng(621)
largest_error = 0.0
for sample_id in range(8):
    x = rng.normal(size=(1, 32, 64, 64)).astype(np.float32)
    x.ravel()[:7] = [-3, -1, -0.125, 0, 0.125, 1, 3]
    reference, lowered = [session.run(None, {"x": x})[0] for session in sessions]
    np.testing.assert_allclose(lowered, reference, rtol=1e-6, atol=1e-7)
    largest_error = max(largest_error, np.abs(lowered - reference).max())
    if sample_id == 0:
        x.tofile("test_input.bin")
        reference.tofile("test_reference.bin")
print(f"Softsign 8/8; max absolute float rewrite error: {largest_error:.8g}")

if Path("board_softsign.bin").is_file():
    result = np.fromfile("board_softsign.bin", dtype=np.float32)
    reference = np.fromfile("test_reference.bin", dtype=np.float32)
    if result.shape != reference.shape or not np.isfinite(result).all():
        raise ValueError("Invalid board output")
    error = np.abs(result - reference)
    print(f"Board vs float reference: count={error.size}, max={error.max():.8f}, "
          f"mean={error.mean():.8f}, p99={np.percentile(error, 99):.8f}")
