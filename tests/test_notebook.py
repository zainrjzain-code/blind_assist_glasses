"""Validation tests for generated Phase 1 Colab notebook."""

import ast
import json
import unittest
from pathlib import Path


class TestColabNotebook(unittest.TestCase):
    def test_phase1_notebook_valid_json_syntax_and_no_secrets(self):
        nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "BlindAssist_Phase1_Stabilized.ipynb"
        self.assertTrue(nb_path.exists())
        raw = nb_path.read_text(encoding="utf-8")
        self.assertNotIn("sk_", raw)
        self.assertNotIn("half=", raw)

        nb = json.loads(raw)
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(len(nb["cells"]), 5)

        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            lines = [ln for ln in cell["source"] if not ln.lstrip().startswith("!")]
            ast.parse("".join(lines), filename=f"cell_{idx}.py")


if __name__ == "__main__":
    unittest.main()
