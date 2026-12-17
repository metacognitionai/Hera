"""A navigation model behind `navigate`: HERA_NAVIGATOR=navgpt3 (NavGPT-3, 8B), uninavid
(Uni-NaVid, `hera_eval/models/navigation/uninavid.py`), omninav (OmniNav, `hera_eval/models/navigation/omninav.py`), navid (NaVid,
`hera_eval/models/navigation/navid.py`) or streamvln (StreamVLN, `hera_eval/models/navigation/streamvln.py`). A model is given only a
public sentence and RGB images.

A leg is one loop for every model (`ModelNavigator._model_go_to`): the budgets (64 model calls,
120 simulated seconds, 20 m, eight stalled moves), the evaluator-side arrival rule, the collision
check of every move and the row that is logged are the same. A `Model` holds what differs: the
cameras it sees with, which images it is sent and for how long they are kept, what the server is
sent, and how its reply becomes base moves. This file holds the loop and NavGPT-3's `Model`.

HERA_NAVIGATOR_URL is the model server (default: the model's own port on 127.0.0.1).
HERA_NAVIGATOR_THEN=planner is for measuring a model leg by leg: after the model's attempt the
planner finishes the leg, so that a reference replay goes on. Both are also read under their first
names, HERA_NAVGPT3_URL and HERA_NAVGPT3_THEN, whichever model is chosen.

Two rules make the robot's rectangular body behave as these models' training bodies do, for
every model alike; each can be switched off for comparison (default on):
HERA_NAVIGATOR_BACKOUT=0/1  a leg that starts with the base against something first backs straight
                            out, as the planner's drives do (`navigation.back_out`);
HERA_NAVIGATOR_SLIDE=0/1    a move that would bring the body into a new contact slides along the
                            obstacle, and a blocked turn steps aside (`ModelNavigator._slide`).

HERA_NAVIGATOR_INSTRUCTIONS=<json file> replaces the sentence "Go to the <category>." by a route
instruction per navigate call, for reference replays: {episode: [{"call": n, "instruction": "..."}]},
n counting the episode's navigate calls from 0. A call without an entry is skipped, and logged so.
`hera_eval/reference/route_instructions.py` writes such a file.
"""
from __future__ import annotations

import base64
import io
import http.client
import json
import math
import os
import time
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from hera_eval.primitives.navigation import (PlannerNavigator, STOPPED_FOR_REQUEST, _navigate, _wrap, back_out, carried_paths,
                         live_body_blockers, live_body_clear, live_grid)
from hera_eval.interface.session import _inside, room_names

VIEWS = ("front", "right", "back", "left")
MAX_STEPS = 64
MAX_SIM_S = 120.0
MAX_DISTANCE_M = 20.0
MAX_STALLS = 8
ARRIVAL_M = 0.8                 # arrived: this near the thing, whichever way the base faces (the usual success
                                # distance of navigation benchmarks is of this order); the skills take their own stance
CHECK_M, CHECK_RAD = 0.04, 0.05  # a move is checked for contact every 4 cm and 0.05 rad
CONTACT_M = 0.001               # sliding starts from within this of the contact
SLIDE_ANGLES_DEG = (15, 30, 45, 60, 75)     # how far a slide may be turned away from the blocked direction
MIN_SLIDE_M = 0.01              # a shorter slide is not carried out
ASIDE_MAX_M = 0.20              # the furthest a blocked turn steps aside: the body's corner is 0.43 m from its
                                # centre and its nearest side 0.255 m, so 0.18 m frees any turn beside a wall
ASIDE_DIRECTIONS = 12           # the directions tried for that step, 30 degrees apart


def make_navigator(episode, out_dir=None, name=None):
    """Both entry points use this switch; importing it never loads torch or simulator modules.
    `name` is the episode as runs name it (case@scene), for HERA_NAVIGATOR_INSTRUCTIONS."""
    backend = os.environ.get("HERA_NAVIGATOR", "planner")
    if backend == "planner":
        return PlannerNavigator(episode)
    if backend in models():
        return ModelNavigator(episode, out_dir=out_dir, model=models()[backend], name=name)
    if backend == "direct":                     # the agent drives the base itself (`hera_eval/models/direct.py`)
        from hera_eval.models.direct import DirectNavigator
        return DirectNavigator(episode, out_dir=out_dir)
    raise ValueError("HERA_NAVIGATOR must be planner, direct, " + " or ".join(models()))


class NavigationCameras:
    """Lazy cameras attached to the base, outside robot.sensors and all perception registries.

    Once created they render with every rendered frame, as the head and wrist cameras do. They were
    switched off between captures before; every switching off and on again left GPU memory behind
    (measured on an L4: 218 MB per capture with three 720x640 cameras, the 23 GB full after about 90
    captures), so nothing switches them off. Left on, memory stays flat and a capture takes 0.7 s
    instead of 1.15 s; every other rendered frame of the episode takes about 0.09 s longer."""
    def __init__(self, views=VIEWS, yaws=(0, -math.pi / 2, math.pi, math.pi / 2), height=1.5, size=(400, 400),
                 fov_deg=120.0, name="navgpt3"):
        self.views, self.yaws, self.height, self.size, self.fov_deg, self.name = views, yaws, height, size, fov_deg, name
        self.cameras = []

    def _create(self, env):
        from pxr import Gf, UsdGeom
        from evaluation_benchmarks.isaac_runtime.sensors import ICamera
        from evaluation_benchmarks.manipulation.grasp import _session_edits

        if len(self.cameras) < len(self.views):
            robot, stage = env.ctx.robot, env.ctx.stage
            parent = robot.path(robot.config.base_link)
            # A failed construction may be retried on the next action; complete the missing views.
            mounts = list(zip(self.views, self.yaws))
            for name, yaw in mounts[len(self.cameras):]:
                path = f"{parent}/{self.name}_{name}"
                with _session_edits(stage):
                    cam = UsdGeom.Camera.Define(stage, path)
                    xf = UsdGeom.Xformable(cam)
                    xf.ClearXformOpOrder()
                    # Above the moving head and arm, looking level; no head joint is moved.
                    xf.AddTranslateOp().Set(Gf.Vec3d(0, 0, self.height))
                    rotation = Gf.Matrix4d().SetLookAt(Gf.Vec3d(0, 0, 0),
                                                     Gf.Vec3d(math.cos(yaw), math.sin(yaw), 0),
                                                     Gf.Vec3d(0, 0, 1)).GetInverse().ExtractRotationQuat()
                    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(rotation)
                    cam.CreateFocalLengthAttr(10.0)
                    aperture = 20 * math.tan(math.radians(self.fov_deg / 2))       # the horizontal field of view
                    cam.CreateHorizontalApertureAttr(aperture)
                    cam.CreateVerticalApertureAttr(aperture * self.size[1] / self.size[0])
                    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
                camera = ICamera.create(name=f"{self.name}_{name}", prim_path=path, rgba=True,
                                        distance_to_image_plane=False, camera_params=False, resolution=tuple(self.size))
                self.cameras.append(camera)

    def capture(self, env):
        import numpy as np
        self._create(env)
        receipt = env.backend.synchronize_render_state(env.ctx)
        # Newly attached annotators need more warm-up than existing head/wrist products.
        # Bound it, validate every buffer, and never advance physics to obtain pixels.
        for attempt in range(32):
            # Use the configured zero-delta capture mode, which waits for annotator completion.
            env.backend.render(env.ctx, env.config)
            frames = [np.asarray(camera.get_rgba()) for camera in self.cameras]
            shape = (self.size[1], self.size[0], 4)
            valid = len(frames) == len(self.views) and all(frame.shape == shape for frame in frames)
            if valid and attempt >= 3:
                break
        env.backend.verify_render_state(env.ctx, receipt)
        if not valid:
            raise RuntimeError(f"navigation cameras invalid after 32 renders: {[frame.shape for frame in frames]}")
        return [frame[..., :3].copy() for frame in frames]


def encode_image(image):
    from PIL import Image
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


@dataclass(frozen=True)
class Model:
    """What differs between the navigation models behind `navigate`. The leg itself does not."""
    name: str                                   # the value of HERA_NAVIGATOR
    url: str                                    # where its server listens unless HERA_NAVIGATOR_URL says otherwise
    cameras: Callable[[], Any]                  # the cameras it sees with (attached to the base)
    fresh_leg: bool                             # its history starts empty at every leg
    keep: Callable[[List[Any], List[str]], List[Any]]       # (history, the views just taken) -> history
    payload: Callable[[str, List[Any], Dict[str, Any]], Dict[str, Any]]   # (sentence, history, leg) -> what the server is sent
    sent: Callable[[List[Any]], List[Any]]      # history -> history, once the server has replied
    # the reply -> (base moves executed in turn, each [forward m, left m, counter-clockwise rad] from
    # where the base then stands; whether the model stops after them; what the leg's row keeps of it)
    moves: Callable[[Dict[str, Any]], Tuple[List[List[float]], bool, Dict[str, Any]]]
    # a public category or room name -> the sentence, where the model was trained on another wording
    instruction: Callable[[str], str] = lambda noun: f"Go to the {noun}."


def models():
    """The navigation models by the name HERA_NAVIGATOR chooses them with."""
    from hera_eval.models.navigation.navgpt3 import NAVGPT3
    from hera_eval.models.navigation.navid import NAVID
    from hera_eval.models.navigation.omninav import OMNINAV
    from hera_eval.models.navigation.streamvln import STREAMVLN
    from hera_eval.models.navigation.uninavid import UNINAVID
    return {m.name: m for m in (NAVGPT3, UNINAVID, OMNINAV, NAVID, STREAMVLN)}


def _setting(name):
    """HERA_NAVIGATOR_<name>, or its first name HERA_NAVGPT3_<name>."""
    return os.environ.get("HERA_NAVIGATOR_" + name) or os.environ.get("HERA_NAVGPT3_" + name)


def reference_path(navigator, env, entity, room):
    """Evaluator side: the planner's way from where the base stands to the target, cut at the first
    point that would count as arrived; None when there is none. It is what SPL and nDTW compare a
    model's leg with and what route instructions describe; it never directs a model's motion."""
    if navigator.grid_factory is not live_grid:
        return None                     # planned on the simulator's own map only
    try:
        route = navigator.route(env, entity=entity, room=room)
        if not route:
            return None
        aim = navigator._entity_xy(env, entity) if entity is not None else None
        polygon = navigator.episode["zones"]["rooms"][room]["polygon"] if room is not None else None
        there = (lambda x, y: math.hypot(aim[0] - x, aim[1] - y) <= ARRIVAL_M) if aim is not None else \
            (lambda x, y: _inside(polygon, x, y))
        cut = [route[0]]
        for a, b in zip(route, route[1:]):
            if there(*cut[-1]):
                break
            pieces = max(1, math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.05))
            for i in range(1, pieces + 1):
                point = [a[0] + (b[0] - a[0]) * i / pieces, a[1] + (b[1] - a[1]) * i / pieces]
                if i == pieces or there(*point):
                    cut.append(point)
                    break
        return [[round(v, 3) for v in point] for point in cut]
    except Exception:
        return None


class ModelNavigator(PlannerNavigator):
    """Keep closer/farther unchanged; replace only go_to, with no planner fallback."""
    # Navigation is the model's: a skill may shift the base to its stance only this far. Farther
    # than that it works from where the robot stands, and fails with `out_of_reach` if the thing
    # is beyond its reach; otherwise the skills would do the navigating the model failed to do.
    skills_drive_m = 0.3
    instructed = True           # `navigate` takes the sentence the model is given (`PlanningSession.instructed`)

    def __init__(self, episode, *, out_dir=None, predict=None, cameras=None, model=None, name=None, **kwargs):
        super().__init__(episode, **kwargs)
        self.model = model = model or models()["navgpt3"]
        # Route instructions for this episode's navigate calls, by the call's number; None: "Go to the ...".
        file = _setting("INSTRUCTIONS")
        self.instructions = None if not file else \
            {int(entry["call"]): entry for entry in json.loads(Path(file).read_text()).get(name) or []}
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.cameras = cameras or model.cameras()
        self.predict = predict or self._request
        self.leg = {"session": uuid.uuid4().hex, "calls": 0}      # one per leg; nothing of the episode is in it
        self.public_registry = None
        self.said = None            # the sentence the caller wrote for the next leg (`PlanningSession.navigate`)
        self.history = []
        self.attempts = 0
        self.touching = []          # what the body overlapped where the last move began
        self.facing = None          # how far the base was turned from the thing at the last arrival check

    def bind_public_registry(self, registry):
        self.public_registry = registry

    def _instruction(self, entity, room):
        said, self.said = self.said, None
        if said is not None:
            return said             # written by the caller of `navigate` for this leg: sent as it is
        # Otherwise: only the category already exposed by PlanningSession, or a public room name.
        # No inferred target room, instance coordinates, reference pose or episode text is sent.
        if entity is not None:
            noun = self.public_registry._by_internal[entity].category.replace('_', ' ')
        else:
            noun = {key: name for name, key in room_names(self.episode).items()}[room].replace('_', ' ')
        if self.instructions is None:
            return self.model.instruction(noun)
        # A route instruction written for this navigate call of the reference replay (evaluator
        # side, from `hera_eval/reference/route_instructions.py`): None when the file has none for it, or has one
        # for another target (the replay did not go as the one the file was made from).
        entry = self.instructions.get(self.attempts - 1)
        if entry is None or entry.get("target", noun).replace('_', ' ') != noun:
            return None
        return entry["instruction"]

    def _request(self, instruction, history):
        payload = json.dumps(self.model.payload(instruction, history, self.leg)).encode()
        url = (_setting("URL") or self.model.url).rstrip("/")
        request = urllib.request.Request(url + "/predict", data=payload,
                                         headers={"Content-Type": "application/json"})
        # A busy server drops a connection it has not read yet; the request was not carried out, so it is sent again.
        for attempt in range(6):
            try:
                with urllib.request.urlopen(request, timeout=180) as response:
                    reply = json.load(response)
                self.leg["calls"] += 1
                return reply
            except (http.client.RemoteDisconnected, ConnectionResetError, ConnectionRefusedError) as dropped:
                if attempt == 5:
                    raise
                time.sleep(2.0 * (attempt + 1))

    def _look(self, env, step, index=0):
        """Take the model's views where the base stands and add them to its history."""
        images = self.cameras.capture(env)
        self.history = self.model.keep(self.history, [encode_image(image) for image in images])
        if self.out_dir is not None:
            from PIL import Image
            folder = self.out_dir / "navigation_images"
            folder.mkdir(parents=True, exist_ok=True)
            for view, image in zip(self.cameras.views if hasattr(self.cameras, "views") else VIEWS, images):
                Image.fromarray(image).save(folder / f"{self.attempts:03d}_{step:03d}{'+%d' % index if index else ''}_{view}.png")

    def _arrival(self, env, entity, room):
        # Evaluator-side oracle stop rule: ground-truth entity footprint or room polygon.
        # These values judge stopping and diagnostics only; they never direct motion or reach the model.
        x, y, yaw = env._base_pose()
        if entity is not None:
            aim = self._entity_xy(env, entity)
            if aim is None:
                return False, None
            distance = math.hypot(aim[0] - x, aim[1] - y)
            self.facing = abs(_wrap(math.atan2(aim[1] - y, aim[0] - x) - yaw))     # logged, not judged
            return distance <= ARRIVAL_M, distance
        polygon = self.episode["zones"]["rooms"][room]["polygon"]
        if _inside(polygon, x, y):
            return True, 0.0
        distances = []
        for a, b in zip(polygon, polygon[1:] + polygon[:1]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            t = max(0, min(1, ((x - a[0]) * dx + (y - a[1]) * dy) / max(1e-12, dx * dx + dy * dy)))
            distances.append(math.hypot(x - a[0] - t * dx, y - a[1] - t * dy))
        return False, min(distances)

    def _reference(self, env, entity, room):
        return reference_path(self, env, entity, room)

    def _back_out(self, env):
        """The start rule of a leg, the planner's own (`navigation.back_out`, on the planner's first
        map): a base standing against something backs straight out. Returns the distance backed."""
        if os.environ.get("HERA_NAVIGATOR_BACKOUT", "1") == "0" or self.grid_factory is not live_grid or self.bounds is None:
            return 0.0
        try:
            return round(back_out(env, self.grid_factory(env, self.bounds, carried_paths(env))), 3)
        except Exception:
            return 0.0

    def _slide(self, env, move, sliding=None):
        """What the base does for one commanded move [forward m, left m, counter-clockwise rad]:
        the pieces it carries out one after the other (each in the base frame it then has) and a
        record {"asked", "done", "slid"} of the call. The only knowledge used is whether the body,
        at a pose, would overlap something it does not overlap where the move begins. Nothing is
        planned and the target's position is never used.

        1. The free part. The commanded move, translation and turn together, is followed up to
           the first new contact (checked every 4 cm and 0.05 rad). A free move is carried out as
           commanded, and with HERA_NAVIGATOR_SLIDE=0 this is all. Otherwise the translation is
           followed to within 1 mm of the contact, and what is left of the move goes on:
        2. The turn that is left is made in place as far as it is free. If it is not all free (a
           corner of the rectangular body would sweep into something; the models assume a body
           that turns in place), the base first steps aside: by the shortest straight step, of
           4, 8, ... 20 cm in twelve directions (straight back first, then alternately to either
           side of it), from whose end the whole turn is free. Without such a step it turns as
           far as it can.
        3. The displacement that is left slides. It is tried as it is and turned 15, 30, 45, 60
           and 75 degrees to its left and right, each time shortened by the cosine of that angle
           (its component along that direction), up to the first new contact. Of these, the one
           that gets furthest along the displacement that was left is carried out (on a tie the
           smaller angle, then the left); none shorter than 1 cm is. So a move straight into a
           wall ends at the wall, and an oblique one goes on along it, never further than was
           commanded and never away from where the command pointed.

        "slid" is "" for a move carried out as commanded or only cut short, else "aside", "slide"
        or "aside+slide". "done" is the sum of the pieces in the frame the move was commanded in.
        `sliding` False is step 1 alone whatever the setting (the agent's own `drive`)."""
        x, y, yaw = env._base_pose()
        dx, dy, turn = move
        c, s = math.cos(yaw), math.sin(yaw)
        wx, wy = c * dx - s * dy, s * dx + c * dy
        held = carried_paths(env)
        if self.body_clear is live_body_clear:
            # What the body touches where it stands (the table it has just worked at, a wall at
            # its back) does not hold it there: only a new contact stops the move.
            self.touching = live_body_blockers(env, x, y, yaw, held)
            held = [*held, *self.touching]
        if sliding is None:
            sliding = os.environ.get("HERA_NAVIGATOR_SLIDE", "1") != "0"

        def free(px, py, pyaw, ax, ay, at, exact=sliding):
            """The fraction of a straight move (world metres, radians) from a pose that is free."""
            if self.body_clear is None:
                return 1.0
            clear = lambda f: self.body_clear(env, px + f * ax, py + f * ay, pyaw + f * at, held)
            count = max(1, math.ceil(math.hypot(ax, ay) / CHECK_M), math.ceil(abs(at) / CHECK_RAD))
            low = next((step - 1 for step in range(1, count + 1) if not clear(step / count)), count) / count
            high = min(1.0, low + 1 / count)
            while exact and (high - low) * math.hypot(ax, ay) > CONTACT_M:
                middle = (low + high) / 2
                low, high = (middle, high) if clear(middle) else (low, middle)
            return low

        f = free(x, y, yaw, wx, wy, turn)
        pieces, how = [[f * dx, f * dy, f * turn]], []
        px, py, pyaw = x + f * wx, y + f * wy, yaw + f * turn

        def piece(ax, ay, at):
            nonlocal px, py, pyaw
            pc, ps = math.cos(pyaw), math.sin(pyaw)
            pieces.append([pc * ax + ps * ay, -ps * ax + pc * ay, at])
            px, py, pyaw = px + ax, py + ay, pyaw + at

        if sliding and f < 1:
            rx, ry, rt = (1 - f) * wx, (1 - f) * wy, (1 - f) * turn
            if abs(rt) > 1e-6:
                g = free(px, py, pyaw, 0.0, 0.0, rt)
                if g < 1:
                    ways = sorted(range(ASIDE_DIRECTIONS), key=lambda k: (min(k, ASIDE_DIRECTIONS - k), k))
                    for length, k in ((n * CHECK_M, k) for n in range(1, round(ASIDE_MAX_M / CHECK_M) + 1) for k in ways):
                        angle = pyaw + math.pi + 2 * math.pi * k / ASIDE_DIRECTIONS
                        ax, ay = length * math.cos(angle), length * math.sin(angle)
                        if free(px, py, pyaw, ax, ay, 0.0, False) == 1 and free(px + ax, py + ay, pyaw, 0.0, 0.0, rt) == 1:
                            piece(ax, ay, 0.0)
                            g, how = 1.0, ["aside"]
                            break
                if g > 0:
                    piece(0.0, 0.0, g * rt)
            left = math.hypot(rx, ry)
            if left >= MIN_SLIDE_M:
                best = None
                for degrees in (0, *(sign * a for a in SLIDE_ANGLES_DEG for sign in (1, -1))):
                    ca, sa = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
                    ax, ay = ca * (ca * rx - sa * ry), ca * (sa * rx + ca * ry)
                    k = free(px, py, pyaw, ax, ay, 0.0)
                    if k * left * ca >= MIN_SLIDE_M and (best is None or k * ca * ca > best[0] + 1e-9):
                        best = (k * ca * ca, k * ax, k * ay, degrees)
                if best is not None:
                    piece(best[1], best[2], 0.0)
                    how += ["slide"] if best[3] else []
        pieces = [p for p in pieces if any(abs(v) > 1e-6 for v in p)]
        gx, gy = px - x, py - y
        done = [c * gx + s * gy, -s * gx + c * gy, pyaw - yaw]
        return pieces, {"asked": [round(v, 4) for v in move], "done": [round(v, 4) for v in done], "slid": "+".join(how)}

    def go_to(self, env, *, entity=None, room=None):
        hint, self.pose_hint = self.pose_hint, None     # a reference working pose never steers the model
        known = getattr(self.public_registry, "_by_internal", {})
        if room is None and entity not in known:
            self.said = None
            # A drive to a point (a replay's working pose, a skill's standing spot) has no words
            # to give the model; it stays with the planner.
            self.pose_hint = hint
            return super().go_to(env, entity=entity, room=room)
        ok, reason = self._model_go_to(env, entity, room)
        if _setting("THEN") == "planner":
            # A probe of the model alone: the planner then finishes the leg, so that the next leg
            # starts where the reference has it. The model's own result is in navigation.jsonl.
            self.pose_hint = hint
            ok, reason = super().go_to(env, entity=entity, room=room)
        return ok, reason

    def _model_go_to(self, env, entity, room):
        self.attempts += 1
        row = {"attempt": self.attempts, "instruction": None, "instruction_by": "planner" if self.said is not None else "rule",
               "kind": "room" if room is not None else "thing",
               "steps": 0, "motion_steps": 0, "travel_m": 0.0, "calls": [], "ok": False, "reason": "path_blocked"}
        try:
            sentence = self._instruction(entity, room)
        except Exception as exc:
            sentence = exc                  # reported as this leg's failure below
        if sentence is None:
            # No sentence for this leg: the model is not asked and the base stays. Scores leave the leg out.
            row.update(skipped=True, detail="skipped: no route instruction for this navigate call")
            return self._log(row)
        # Where the leg begins for the model, the reference path and the scores: after the start rule.
        row["backed_out_m"] = self._back_out(env)
        row["start"] = [round(float(v), 3) for v in env._base_pose()]
        try:
            row["start_distance_m"] = self._arrival(env, entity, room)[1]
        except Exception:
            row["start_distance_m"] = None
        row["reference"] = self._reference(env, entity, room)
        row["path"] = [row["start"][:2]]
        start_time = env.elapsed_s
        stalls = 0
        self.leg = {"session": uuid.uuid4().hex, "calls": 0}
        if self.model.fresh_leg:
            self.history = []
        try:
            if isinstance(sentence, Exception):
                raise sentence
            row["instruction"] = sentence
            # Each attempt ends at 64 policy calls, 120 simulated seconds, 20 m travelled,
            # or eight consecutive moves below 1 cm and 2 degrees. Every exhausted budget is path_blocked.
            # History is episode-local and kept as the model's spec says (`Model.keep`, `Model.fresh_leg`).
            for step in range(MAX_STEPS):
                if env.episode_over is not None or env.elapsed_s - start_time >= MAX_SIM_S or row["travel_m"] >= MAX_DISTANCE_M:
                    row["detail"] = "simulation or travel budget exhausted"
                    break
                if self.should_stop is not None and self.should_stop():
                    row.update(reason="interrupted", detail=STOPPED_FOR_REQUEST)
                    break
                self._look(env, step)
                started = time.monotonic()
                reply = self.predict(row["instruction"], self.history)
                moves, stop, said = self.model.moves(reply)
                row["steps"] += 1
                call = {"wall_s": time.monotonic() - started, "history_steps": len(self.history),
                        **said, "server": reply.get("metrics")}
                self.history = self.model.sent(self.history)
                row["calls"].append(call)
                # Always obtain a policy observation before the first arrival check, including at spawn.
                if self._arrival(env, entity, room)[0]:
                    row.update(ok=True, reason=None, detail="arrived")
                    break
                ended = False
                for index, move in enumerate(moves):
                    if index:
                        self._look(env, step, index)        # a model that acts more than once per call sees every step
                    before = env._base_pose()
                    pieces, did = self._slide(env, move)
                    # What the base did for each move the model asked for: `move` (the first) and
                    # `later_moves`, with what was asked and whether it slid in the same order.
                    if index:
                        call.setdefault("later_moves", []).append(did["done"])
                    else:
                        call.update(move=did["done"], touching=len(self.touching))
                    call.setdefault("asked", []).append(did["asked"])
                    call.setdefault("slid", []).append(did["slid"])
                    status = "blocked"
                    for piece in pieces:
                        status = _navigate(env, *piece, self.should_stop)
                        if status == STOPPED_FOR_REQUEST:
                            break
                    row["motion_steps"] += 1
                    after = env._base_pose()
                    moved = math.hypot(after[0] - before[0], after[1] - before[1])
                    row["travel_m"] += moved
                    row["path"].append([round(float(after[0]), 3), round(float(after[1]), 3)])
                    if status == STOPPED_FOR_REQUEST:
                        row.update(reason="interrupted", detail=status)
                    elif self._arrival(env, entity, room)[0]:
                        row.update(ok=True, reason=None, detail="arrived")
                    else:
                        stalls = stalls + 1 if moved < 0.01 and abs(_wrap(after[2] - before[2])) < math.radians(2) else 0
                        if stalls < MAX_STALLS:
                            continue
                        row["detail"] = "eight stalled policy moves"
                    ended = True
                    break
                if ended:
                    break
                if stop:
                    # The model's own stop ends the leg; the arrival rule above has just judged where it stands.
                    row["detail"] = "the model stopped short of the goal"
                    break
            else:
                row["detail"] = "64 policy calls exhausted"
        except Exception as exc:
            # Transport/model/camera failures are evaluator diagnostics, never new public failure reasons.
            row["detail"] = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                row["distance_m"] = self._arrival(env, entity, room)[1] if entity is not None or room is not None else None
            except Exception as exc:
                row["distance_m"] = None
                row.update(ok=False, reason="path_blocked")
                row["detail"] = row.get("detail", "") + f"; stop check failed: {type(exc).__name__}: {exc}"
            row["sim_s"] = env.elapsed_s - start_time
            row["end"] = [round(float(v), 3) for v in env._base_pose()]
            row["heading_error_rad"] = round(self.facing, 3) if entity is not None and self.facing is not None else None
            self._log(row)
        return row["ok"], row["reason"]

    def _log(self, row):
        """Write a leg's row to navigation.jsonl (evaluator side). Returns the leg's (ok, reason)."""
        self.last_detail = json.dumps(row, default=str)
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with (self.out_dir / "navigation.jsonl").open("a") as log:
                log.write(self.last_detail + "\n")
        print(f"[{self.model.name}] " + self.last_detail, flush=True)
        return row["ok"], row["reason"]


NavGPT3Navigator = ModelNavigator       # its first name
