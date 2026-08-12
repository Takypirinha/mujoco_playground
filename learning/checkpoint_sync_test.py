"""Tests for persistent RSL-RL checkpoint mirroring."""

from pathlib import Path

from absl.testing import absltest

from learning import checkpoint_sync


class CheckpointSyncTest(absltest.TestCase):

  def test_sync_run_files_mirrors_supported_artifacts(self) -> None:
    source = Path(self.create_tempdir("source").full_path)
    destination = Path(self.create_tempdir("destination").full_path)
    (source / "checkpoints").mkdir()
    artifacts = {
        "model_50.pt": "model",
        "events.out.tfevents.test": "events",
        "training_config.json": "training",
        "run_metadata.json": "metadata",
        "checkpoints/config.json": "environment",
    }
    for relative_path, content in artifacts.items():
      (source / relative_path).write_text(content, encoding="utf-8")
    (source / "ignored.txt").write_text("ignored", encoding="utf-8")

    checkpoint_sync.sync_run_files(source, destination)

    for relative_path, content in artifacts.items():
      self.assertEqual(
          (destination / relative_path).read_text(encoding="utf-8"), content
      )
    self.assertFalse((destination / "ignored.txt").exists())
    self.assertEmpty(list(destination.rglob("*.tmp")))


if __name__ == "__main__":
  absltest.main()
