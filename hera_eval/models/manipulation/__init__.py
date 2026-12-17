"""Manipulation models behind `pick`, `place`, `open`, `close`, `turn_on` and `turn_off`.

    manipulator.py  the attempt, the same for every model and skill: the start posture, the budget, the
                    rules by which the simulator measures success, the logged row; `Model` (what differs
                    between models), `models()` (the registry) and `make_manipulator` (the HERA_MANIPULATOR switch)
    pi05.py         pi0.5 (`pi05_droid`)
    gr00t.py        GR00T N1.7 (`GR00T-N1.7-DROID`)
    cosmos3.py      Cosmos3-Edge (`Cosmos3-Edge-Policy-DROID`)
    exterior.py     the two exterior cameras of a DROID robot station, for checkpoints trained with them

A model is given a sentence, its camera images and the arm's joint and gripper positions, nothing else.
"""
