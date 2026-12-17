"""Write the fixed list of manipulation instructions every manipulation model is measured on.

    python hera_eval/reference/manipulation_instructions.py EPISODES.txt REPLAYS_DIR > hera_eval/reference/manipulation_instructions.jsonl

EPISODES.txt names the episodes (case@scene, one per line); REPLAYS_DIR holds the reference replay of
each (`<episode>/actions.jsonl`, the tool calls of its scripted reference). Every pick, place, open,
close, turn_on and turn_off of a replay becomes one line: the episode, the call's index in
`actions.jsonl` (`call`), its number among the episode's manipulation calls (`n`, from 1), the skill
and the sentence. The sentence is `hera_eval.models.manipulation.manipulator.sentence` on the categories of the
things the call names, the rule a model's sentence is made by when the call is run; so a run can be
checked against this list line by line (`hera_eval/scoring/manipulation_scores.py`).
"""
import json
import sys
from pathlib import Path

if not __package__:
    import runpy
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "paths.py"), run_name="__main__")
from hera_eval.models.manipulation.manipulator import SKILLS, sentence     # noqa: E402


def instructions(episode: str, actions: Path):
    calls = [json.loads(line) for line in actions.read_text().splitlines() if line.strip()]
    mapping = actions.with_name("entity_map.json")
    if mapping.exists():
        entities = json.loads(mapping.read_text())["entities"]
        category = {name: entity["category"] for name, entity in entities.items()}
    else:  # Legacy replays recorded before the evaluator wrote a map.
        category = {}
        for call in calls:
            result = call.get("result") or {}
            for row in (result.get("objects") or []) + (result.get("furniture") or []):
                category[row["id"]] = row["category"]
    held, n = None, 0
    for index, call in enumerate(calls):
        skill, args = call["action"], call.get("args") or {}
        if skill not in SKILLS:
            continue
        n += 1
        if skill == "pick":
            held = args["target"]
            text = sentence("pick", category[held])
        elif skill == "place":
            text = sentence("place", category[held], onto=category[args["target"]], relation=args["relation"],
                            next_to=category[args["next_to"]] if args.get("next_to") else None)
        else:
            text = sentence(skill, category[args["target"]])
        yield {"episode": episode, "call": index, "n": n, "skill": skill, "sentence": text}


if __name__ == "__main__":
    names, replays = Path(sys.argv[1]).read_text().split(), Path(sys.argv[2])
    for name in names:
        for row in instructions(name, replays / name / "actions.jsonl"):
            print(json.dumps(row))
