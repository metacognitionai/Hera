"""Evaluator-only shortest-path baseline using HERA's public navigate operation."""
import math
from .episodes import prepare, relative_waypoints
from .grid import xy

def rollout_shortest_path(env, episode, grid, directory, *, max_calls=1000):
    episode=prepare(episode,grid)
    recorder=env.enable_navigation_evaluation(episode,grid,directory)
    remaining=[xy(p) for p in episode["shortest_path"]]
    reason="call_budget";calls=0
    while calls<max_calls and not env.episode_over:
        pose=env._base_pose()  # evaluator-only measured pose, never model input
        while remaining and math.dist(xy(pose),remaining[0])<=.03:remaining.pop(0)
        if not remaining or grid.distance(pose,episode["goal_position"])<episode["success_distance"]:
            reason="agent_stop";break
        # Furthest collision-free waypoint within the existing 2m public bound.
        target=remaining[0]
        for p in remaining:
            if math.dist(xy(pose),p)<=1.9 and grid.segment_free(pose,p):target=p
            else:break
        command=next(relative_waypoints([target],pose))
        reply=env.navigate(**command);calls+=1
        while reply["navigation"]["status"]=="running" and calls<max_calls and not env.episode_over:
            reply=env.navigate(navigation_id=reply["navigation"]["id"]);calls+=1
        if reply["navigation"]["status"] not in ("reached","running"):
            reason=reply["navigation"].get("reason") or reply["navigation"]["status"];break
    if not env.episode_over:
        env.finish_episode()
    result=recorder.result
    return {"metrics":result,"baseline":"privileged_shortest_path_follower","calls":calls,
            "execution_reason":reason}
