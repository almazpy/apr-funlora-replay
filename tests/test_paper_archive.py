"""Check the archive as distributed, without a TeX installation."""

import io
import os
import tarfile

from scripts.build_paper import OUT, PAPER, SOURCES, write_archive


def test_archive_contents_and_metadata(tmp_path):
    data = (OUT / "arxiv-source.tar.gz").read_bytes()
    assert data[3:8] == bytes(5)  # no gzip name flag or timestamp
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        assert archive.getnames() == [*SOURCES, "main.bbl"]
        for member in archive:
            assert member.isfile() and member.mode == 0o644
            assert member.uid == member.gid == member.mtime == 0
            assert not (member.uname or member.gname or member.pax_headers)
            content = archive.extractfile(member).read()
            if member.name in SOURCES:
                assert content == (PAPER / member.name).read_bytes()
            path = tmp_path / member.name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            os.utime(path, (1000000, 1000000))

    # Repacking from a different directory with different file mtimes is stable.
    first = io.BytesIO()
    write_archive(tmp_path, first)
    os.utime(tmp_path / "main.tex", (2000000, 2000000))
    second = io.BytesIO()
    write_archive(tmp_path, second)
    assert first.getvalue() == second.getvalue()
