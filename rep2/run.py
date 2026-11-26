"""The one entry point. From the repo root:

  python -m rep2.run evidence <task> [--heads]    real attention for generate/evaluate (GPU job) -> out/evidence/<task>/
  python -m rep2.run generate <run> [options]    generate programs for heads (synthesis/)   -> out/libraries/<run>/
  python -m rep2.run paper [steps] [options]     the paper's GPT-2 experiments (paper/)     -> out/reproduction/<library>/
  python -m rep2.run patterns <task> <source>...  run the sources' programs once, in parallel (CPU)  -> out/patterns/<task>/
  python -m rep2.run evaluate <task> <source>...  replace a task's circuit by each source, measure (evaluation/)
                                                 -> out/evaluation/<task>/<source>.csv

Each command's options are in its module docstring (evaluation/evidence.py, synthesis/__main__.py,
paper/reproduction.py, evaluation/patterns.py, evaluation/evaluate.py).
"""
import importlib
import sys

COMMANDS = {  # command -> module with cli(argv); imported only when used, so one command doesn't load the others
    "evidence": "rep2.evaluation.evidence",
    "generate": "rep2.synthesis.__main__",
    "paper": "rep2.paper.reproduction",
    "patterns": "rep2.evaluation.patterns",
    "evaluate": "rep2.evaluation.evaluate",
}


def main(argv):
    if not argv or argv[0] not in COMMANDS:
        print(__doc__)
        sys.exit(1)
    importlib.import_module(COMMANDS[argv[0]]).cli(argv[1:])


if __name__ == "__main__":
    main(sys.argv[1:])
