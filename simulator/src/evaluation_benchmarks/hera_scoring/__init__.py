"""HERA scoring 1.0: the evaluation pipeline over the HERA case logs.

    spec       the scoring package (40 case mappings, 598 criteria, checksums and case ID aliases)
    evidence   one run's case log reconstructed once (current state, history, availability)
    adapter    case-adapter base, verdict shorthands and the shared predicate patterns
    cases/     the 40 case adapters (one module per case)
    metrics    HERA-SR, GCR, PCR, ERS (by family, with coverage), SPE; fixed-grid aggregation
    score      run records (units, criteria, opportunities, episode metrics) and the grid aggregate
    report     the detailed per-run failure report (where exactly a policy failed)
    runs       run discovery, the run grid, references and the versioned run manifest

The command line is ``scripts/hera_score.py``. Pure Python: no simulator.
"""
