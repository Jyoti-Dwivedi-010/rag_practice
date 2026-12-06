# Failed attempts and what we changed

Write each one down when it happens, not at the end.

| # | What we tried | What went wrong | What we did instead |
|---|---|---|---|
| 1 | Default `pip install torch` | The newest PyTorch builds target newer CUDA than this server's driver (CUDA 12.4) | Pinned `torch==2.6.0` from the cu124 index, the build already proven on this machine |
| 2 | Stopping the first install with `pkill -f "<pattern>"` | The pattern also matched the shell running the command, so the shell killed itself | Find the process ID first, then kill that ID |
| 3 | Ollama models in a Docker named volume | Docker stores volumes on the system disk, which was 98% full on a shared server | Bind-mounted `/storage/jyoti1/ollama` (2.9 TB free), ran the container as our own user, deleted the old volume |
| 4 | One reranker-score threshold for "not found" | Near-topic unanswerable questions (salary, revenue) score 0.16–0.22, above an answerable one (0.18) | Kept a low threshold (0.05) for clearly off-topic questions and rely on the LLM's `answerable` field for the rest; both are measured in `eval/` |
| 5 | Running a helper script from the scratch folder | `ModuleNotFoundError: app`, because Python adds the script's folder to the path, not the project | Run with `PYTHONPATH=.` or as a module (`python -m ...`) |
