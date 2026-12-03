"""Expected experiment grid (imported by verify_and_analyze.py)."""
EPOCHS = 30
RUNS = []
for seed in (0, 1, 2):
    for aug in (0, 1):
        for filt, kind in [("delta1", "blur"), ("rect2", "blur"), ("tri3", "blur"), ("bin5", "blur"), ("delta1", "aps")]:
            RUNS.append((filt, kind, "circular", aug, seed))
    for filt, kind in [("delta1", "blur"), ("bin5", "blur"), ("delta1", "aps")]:
        RUNS.append((filt, kind, "zeros", 0, seed))
