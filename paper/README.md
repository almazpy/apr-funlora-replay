# Building the paper

The figure and table workflow uses the exported, per-run CSVs in [results](../results/). It runs on CPU and requires no GitHub access, CIFAR files or model weights. Use Python 3.12, pdfLaTeX and BibTeX. The tested environment used TeX Live 2026, Latin Modern, and the standard geometry, AMS, booktabs, graphicx, xcolor, hyperref and url packages. From the repository root run the following commands.

```bash
python -m pip install -r requirements-paper.txt
python scripts/paper_numbers.py
python scripts/plot_protocol.py
python scripts/plot_results.py
python scripts/build_paper.py
```

The numbers script checks the recorded budgets, final counts, paired seed intersections and task-boundary random-state matches. The build script compiles the source with BibTeX, packs only the files needed to typeset it, extracts the archive in a fresh directory, and runs pdfLaTeX again using the included `main.bbl`. It fails on unresolved references or overfull boxes. Outputs are [the PDF](../output/manuscript.pdf) and [the source archive](../output/arxiv-source.tar.gz).
