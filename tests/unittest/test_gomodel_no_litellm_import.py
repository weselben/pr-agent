"""The default CLI and gateway server modules must not import LiteLLM."""

import subprocess
import sys
from pathlib import Path


def test_default_runtime_imports_do_not_load_litellm():
    repo_root = Path(__file__).resolve().parents[2]
    check = """
import sys
import pr_agent.cli
import pr_agent.servers.github_action_runner
import pr_agent.servers.github_polling
loaded = any(name == 'litellm' or name.startswith('litellm.') for name in sys.modules)
raise SystemExit(1 if loaded else 0)
"""
    result = subprocess.run(
        [sys.executable, "-c", check],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
