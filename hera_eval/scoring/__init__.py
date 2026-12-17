"""Numbers from scored episode folders. Nothing here runs a simulator, a model or the scorer.

The official scorer (simulator/scripts/hera_score.py) runs once per episode (via `hera-eval score` or `hera-eval replay`)
and writes `score/` in the episode folder. These programs only read those files.

    checkpoints.py           every authored checkpoint as passed, not passed or not applicable
    paper_metrics.py         SR, GCR, PCR, ERS and SPE of a run as the paper defines them, and capability scores
    checkpoint_counts.py     the counts behind the paper's figures: checkpoints passed by aspect, capability and scenario
    navigation_scores.py     SR, SPL and nDTW of the navigate calls of a run with a navigation model
    manipulation_scores.py   success per skill of a run with a manipulation model
"""
