"""Docker-backed tests. Skipped unless Docker and the sandbox image are available:

docker build -t hearth-sandbox:latest sandbox/
"""

import shutil
import subprocess

import pytest

from hearth.config import SandboxConfig
from hearth.hands import DockerSandbox, SandboxHand, WarmPool


def _image_available() -> bool:
    if shutil.which("docker") is None:
        return False
    r = subprocess.run(["docker", "image", "inspect", SandboxConfig().image], capture_output=True)
    return r.returncode == 0


pytestmark = [pytest.mark.docker, pytest.mark.skipif(not _image_available(), reason="sandbox image not built")]


@pytest.fixture
async def hand():
    sb = await DockerSandbox.create(SandboxConfig())
    yield SandboxHand(sb)
    await sb.destroy()


async def test_bash_and_files(hand):
    await hand.execute("write_file", {"path": "/workspace/a/b.txt", "content": "hi 你好\n"}, "k1")
    out = await hand.execute("read_file", {"path": "/workspace/a/b.txt"}, "k2")
    assert out.output == "hi 你好\n"
    out = await hand.execute("bash", {"command": "echo $((6*7)); exit 3"}, "k3")
    assert out.status == "error" and "[exit 3]" in out.output and "42" in out.output


async def test_lookup_returns_recorded_bash_result(hand):
    await hand.execute("bash", {"command": "echo once >> /workspace/count; cat /workspace/count"}, "s:c1")
    recorded = await hand.lookup("s:c1", wait_s=0)
    assert recorded is not None and "once" in recorded.output
    assert await hand.lookup("s:never-ran", wait_s=0) is None


async def test_no_network(hand):
    probe = "python -c \"import socket; socket.create_connection(('1.1.1.1', 53), 2)\""
    out = await hand.execute("bash", {"command": probe}, "n")
    assert out.status == "error"


async def test_warm_pool_claim_is_fast():
    cfg = SandboxConfig(min_idle=1)
    pool = WarmPool(cfg)
    await pool.start()
    try:
        sb = await pool.claim()
        assert pool.claim_latencies_ms[-1] < 50  # warm: no container start on the hot path
        await pool.release(sb)
    finally:
        await pool.close()
