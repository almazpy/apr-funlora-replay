"""Assemble only the files needed to typeset the paper, and test a clean build."""

import argparse
import gzip
import hashlib
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
OUT = ROOT / "output"
SOURCES = (
    "main.tex",
    "related.tex",
    "numbers.tex",
    "figures/readouts.pdf",
    "figures/comparison.pdf",
)


def compile_pdf(path, bibtex):
    env = os.environ.copy()
    engine = ["pdflatex", "-halt-on-error", "-interaction=nonstopmode", "main.tex"]
    commands = [engine, ["bibtex", "main"], engine, engine] if bibtex else [engine] * 3
    for cmd in commands:
        log = subprocess.run(
            cmd, check=False, cwd=path, env=env, capture_output=True, text=True, errors="replace"
        )
        if log.returncode:
            raise SystemExit(log.stdout[-2600:] + log.stderr[-900:])
    text = (path / "main.log").read_text(errors="replace")
    flags = (
        "undefined references",
        "undefined citations",
        "Overfull",
        "multiply defined",
        "LaTeX Warning: Citation",
        "LaTeX Warning: Reference",
        "Missing character",
    )
    issues = [line for line in text.splitlines() if any(flag in line for flag in flags)]
    if issues:
        raise SystemExit("\n".join(issues))


def write_archive(stage, archive):
    """Package the submission without inheriting host ownership, paths or times."""
    with (
        gzip.GzipFile(filename="", mode="wb", fileobj=archive, mtime=0) as stream,
        tarfile.open(fileobj=stream, mode="w", format=tarfile.USTAR_FORMAT) as tar,
    ):
        for name in (*SOURCES, "main.bbl"):
            info = tarfile.TarInfo(name)
            info.uid = info.gid = info.mtime = 0
            info.uname = info.gname = ""
            info.mode = 0o644
            with (stage / name).open("rb") as src:
                info.size = os.fstat(src.fileno()).st_size
                tar.addfile(info, src)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-draft", action="store_true", help="build with author field blank")
    args = parser.parse_args()
    if not args.allow_draft and r"\newcommand{\AuthorLine}{}" in (PAPER / "main.tex").read_text():
        raise SystemExit("Author line is blank. Use --allow-draft to make a review copy.")
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "build"
        clean = Path(tmp) / "check"
        for folder in (stage, clean):
            (folder / "figures").mkdir(parents=True)
        for f in (*SOURCES, "references.bib"):
            shutil.copyfile(PAPER / f, stage / f)
        compile_pdf(stage, True)
        archive = Path(tmp) / "arxiv-source.tar.gz"
        with archive.open("wb") as dst:
            write_archive(stage, dst)
        with tarfile.open(archive) as tar:
            assert tar.getnames() == [*SOURCES, "main.bbl"]
            tar.extractall(clean, filter="data")
        compile_pdf(clean, False)
        for src, dest in ((clean / "main.pdf", "manuscript.pdf"), (archive, archive.name)):
            shutil.copyfile(src, OUT / dest)
            print(dest, src.stat().st_size, hashlib.sha256(src.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
