"""Tests for resampling in the csv_to_npz motion loader."""

from pathlib import Path

import numpy as np
import pytest

from mjlab.scripts.csv_to_npz import JOINT_NAMES, MotionLoader


@pytest.mark.parametrize(
  ("input_frames", "output_fps", "expected_frames"),
  [
    (91, 30, 91),
    (91, 50, 151),
    # duration / output_dt is 114.99999999999999 here, so this needs the tolerance.
    (70, 50, 116),
    # The clip ends between two output steps, so no frame goes past the end.
    (92, 50, 152),
  ],
)
def test_motion_loader_keeps_last_frame(
  tmp_path: Path, input_frames: int, output_fps: int, expected_frames: int
) -> None:
  input_fps = 30
  # Base xyz, identity quat (xyzw), and one dof equal to the input frame index.
  rows = np.zeros((input_frames, 8))
  rows[:, 6] = 1.0
  rows[:, 7] = np.arange(input_frames)
  csv_path = tmp_path / "motion.csv"
  np.savetxt(csv_path, rows, delimiter=",")

  loader = MotionLoader(
    motion_file=str(csv_path),
    joint_names=["joint"],
    input_fps=input_fps,
    output_fps=output_fps,
    device="cpu",
  )

  assert loader.output_frames == expected_frames
  last_input_frame = (expected_frames - 1) * input_fps / output_fps
  assert loader.motion_dof_poss[-1].item() == pytest.approx(last_input_frame, abs=1e-4)


def test_motion_loader_rejects_wrong_column_count(tmp_path: Path) -> None:
  csv_path = tmp_path / "motion.csv"
  np.savetxt(csv_path, np.zeros((4, 9)), delimiter=",")
  with pytest.raises(ValueError, match="9 columns"):
    MotionLoader(str(csv_path), ["joint"], input_fps=30, output_fps=50, device="cpu")


def test_motion_loader_preserves_legacy_call_and_arrays(tmp_path: Path) -> None:
  rows = np.zeros((5, 8))
  rows[:, 6] = 1.0
  rows[:, 7] = np.arange(len(rows))
  path = str(tmp_path / "motion.csv")
  np.savetxt(path, rows, delimiter=",")

  original = MotionLoader(path, 50, 50, (2, 5), "cpu")
  explicit = MotionLoader(path, [JOINT_NAMES[0]], 50, 50, "cpu", (2, 5))
  original_arrays, explicit_arrays = original.arrays(), explicit.arrays()
  assert original_arrays.keys() == explicit_arrays.keys()
  for a, b in zip(original_arrays.values(), explicit_arrays.values(), strict=True):
    np.testing.assert_array_equal(a, b)
  np.testing.assert_array_equal(original_arrays["joint_pos"][:, 0], [1, 2, 3, 4])
