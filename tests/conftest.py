"""Keep the tests away from the user's own sweeper config and clusters."""

import pytest


@pytest.fixture(autouse=True)
def _no_user_config(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path_factory.mktemp("xdg")))
    monkeypatch.delenv("SWEEPER_CONFIG", raising=False)
    monkeypatch.delenv("SWEEPER_CLUSTER", raising=False)
