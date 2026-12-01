import sys

import pytest


@pytest.mark.parametrize("client,exception,message", [
    ("python", RuntimeError, "test child failure"),
    ("rust", OSError, "Java reference bridge"),
])
def test_reference_child_failure_is_reported(tmp_path, client, exception, message):
    pytest.importorskip("torch")
    from micro_rts_rs.reference import open_match

    child = [
        sys.executable, "-c",
        "import sys; sys.stdin.buffer.read(1); sys.stderr.write('test child failure'); sys.exit(7)",
    ]
    with open_match((tmp_path, child, None), "unused", 8, client=client) as match:
        with pytest.raises(exception, match=message):
            match.reset()
