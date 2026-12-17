"""Navigation models behind `navigate`.

    navigator.py    the leg, the same for every model: budgets, the arrival rule, the collision check of
                    every move, backing out and sliding, the logged row; `Model` (what differs between
                    models), `models()` (the registry) and `make_navigator` (the HERA_NAVIGATOR switch)
    navgpt3.py      NavGPT-3 (8B)
    uninavid.py     Uni-NaVid
    omninav.py      OmniNav
    navid.py        NaVid
    streamvln.py    StreamVLN

A model is given a sentence and RGB images, nothing else.
"""
