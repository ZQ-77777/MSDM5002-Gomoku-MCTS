# MSDM5002 Final Project – Five-in-a-Row with MCTS

Five-in-a-row on a random board with missing horizontal/vertical edges (HKUST MSDM5002, Fall 2026).
The computer player combines a tactics layer (win / block / VCF search) with Monte Carlo tree search (UCT).

## Quick start

```bash
pip install pygame numpy
python msdm5002_project.py            # play against the computer (you are Black)
python test_project.py                # headless self-check
python pk.py a.py b.py c.py d.py      # round-robin tournament between versions
```

In `msdm5002_project.py`, the last line sets the mode:

| Setting | Mode |
| --- | --- |
| `main(human_color=+1)` | You play Black |
| `main(human_color=-1)` | You play White |
| `main(human_color=0)` | Computer vs computer |

Change `SEED` to get a different board.

See [NOTES.md](NOTES.md) for the team's selection process and tournament rules.
