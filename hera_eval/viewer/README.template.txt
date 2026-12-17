HERA trajectories
=================

Open index.html in a browser. Nothing else is needed: the page reads the data and the images by
relative path, so the folder can be moved, zipped and unzipped anywhere as long as it stays whole.

  index.html                       the viewer: a table of all episodes; click one to compare runs step by step
  data/index.json                  the runs, and each run's outcome on every episode
  data/<run>/<episode>.json        one trajectory (see below)
  data/<run>/<episode>.js          the same content, wrapped for the viewer (browsers do not let a page
                                   opened from a folder read .json files directly)
  images/<run>/<episode>/NNN_K.jpg frame K returned by tool call NNN, as the agent received it (640x360)

A trajectory file holds:
  summary     solved or not, goal / process / event scores, checkpoint units passed, tool calls, times
  model, harness, effort, delivery
  trace       authored calls, source steps and timing for scripted replays
  messages    what the people said, with simulated times
  not_passed  the checkpoint units that were not full, with the scorer's reason
  steps       in order: "user" (a person's message), "think" and "say" (the agent's own text, as far as
              its harness records it), "tool" (tool, args, the full result, and the paths of its frames)

The scripted reference uses actions.jsonl for full observations and replay.json for
dialogue. Agent transcripts and frames are included when available. Review agent
logs for private content before sharing an export.
