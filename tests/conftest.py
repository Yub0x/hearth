import pytest

from hearth.session import EventStore


@pytest.fixture
def store(tmp_path):
    return EventStore(str(tmp_path / "hearth.db"))
