"""Basic Python environment smoke tests."""

import importlib
import sys
import unittest
from pathlib import Path


class EnvironmentSmokeTests(unittest.TestCase):
    """Verify the Python runtime, virtual environment, and initial package layout."""

    def test_python_version_supported(self) -> None:
        """Project requires Python 3.11 or newer."""
        self.assertGreaterEqual(sys.version_info[:2], (3, 11))

    def test_running_in_virtual_environment(self) -> None:
        """Interpreter should be running inside an isolated virtual environment."""
        self.assertNotEqual(sys.prefix, sys.base_prefix)

    def test_project_packages_importable(self) -> None:
        """Initial top-level modules and subpackages should import without error."""
        for module_name in ("main", "config", "agent", "tool_registry", "models", "hardware"):
            with self.subTest(module=module_name):
                module = importlib.import_module(module_name)
                self.assertIsNotNone(module)

    def test_pyproject_exists(self) -> None:
        """Project configuration file should exist at repository root."""
        root = Path(__file__).resolve().parent.parent
        self.assertTrue((root / "pyproject.toml").is_file())


if __name__ == "__main__":
    unittest.main()
