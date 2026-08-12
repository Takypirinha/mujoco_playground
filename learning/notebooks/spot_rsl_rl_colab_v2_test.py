"""Static checks for the version-controlled Spot RSL-RL Colab notebook."""

import json
from pathlib import Path

from absl.testing import absltest


class SpotRslRlColabNotebookTest(absltest.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.path = Path(__file__).with_name("spot_rsl_rl_colab_v2.ipynb")
    self.notebook = json.loads(self.path.read_text(encoding="utf-8"))

  def test_notebook_is_clean_and_reviewable(self) -> None:
    self.assertLess(self.path.stat().st_size, 100_000)
    for cell in self.notebook["cells"]:
      self.assertNotIn("resources", cell.get("metadata", {}).get("colab", {}))
      if cell["cell_type"] == "code":
        self.assertIsNone(cell["execution_count"])
        self.assertEmpty(cell["outputs"])

  def test_campaign_is_defined_before_restore(self) -> None:
    sources = [
        "".join(cell.get("source", [])) for cell in self.notebook["cells"]
    ]
    campaign_index = next(
        index for index, source in enumerate(sources) if "RUN_NAME =" in source
    )
    restore_index = next(
        index
        for index, source in enumerate(sources)
        if "Nessun checkpoint trovato" in source
    )
    self.assertLess(campaign_index, restore_index)

  def test_tensorboard_and_paths_are_dynamic(self) -> None:
    source = self.path.read_text(encoding="utf-8")
    self.assertEqual(source.count("%load_ext tensorboard"), 1)
    self.assertIn("%tensorboard --logdir {run_dir}", source)
    self.assertNotIn("SpotArmFlatTerrainJoystick-finetune-seed1", source)


if __name__ == "__main__":
  absltest.main()
