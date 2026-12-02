import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server import App


class OperatorSettings(unittest.TestCase):
    def test_direction_is_saved_without_json_editing(self):
        with tempfile.TemporaryDirectory() as path:
            app=App(Path(path))
            try:
                app.set_direction("counterclockwise")
                self.assertEqual(app.settings["physical_heading"],"counterclockwise")
                self.assertEqual(json.loads(app.settings_path.read_text(encoding="utf-8"))["physical_heading"],"counterclockwise")
                app.controller.initialize("counterclockwise")
                app.controller.worker.join(2)
                self.assertTrue(app.status()["initialized"])
            finally:
                app.store.db.close()


if __name__=="__main__":
    unittest.main()
