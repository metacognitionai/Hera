"""CPU-only prepare/score/aggregate commands; USD maps require the scene runtime."""
import argparse
import json
from pathlib import Path
from .episodes import read_json,load_episodes,prepare
from .grid import OccupancyGrid
from .metrics import evaluate,aggregate
from .report import write_report

def dump(path,data):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    build=sub.add_parser("build-map");build.add_argument("--geometry",required=True);build.add_argument("--output",required=True)
    prep=sub.add_parser("prepare");prep.add_argument("--episodes",required=True);prep.add_argument("--map",required=True);prep.add_argument("--output",required=True)
    score=sub.add_parser("score");score.add_argument("--episode",required=True);score.add_argument("--trajectory",required=True);score.add_argument("--map");score.add_argument("--output",required=True);score.add_argument("--stop",action="store_true");score.add_argument("--upstream-no-stop-required",action="store_true");score.add_argument("--fail-reason",default="");score.add_argument("--beams")
    agg=sub.add_parser("aggregate");agg.add_argument("results",nargs="+");agg.add_argument("--output",required=True)
    args=p.parse_args(argv)
    if args.command=="build-map":
        g=read_json(args.geometry)
        grid=OccupancyGrid.from_boxes(g["bounds"],g["obstacles"],g["resolution"],g["robot_radius"],
                                     {"geometry_source":str(Path(args.geometry).resolve()),"kind":"declared_world_xy_obstacle_boxes",**g.get("provenance",{})})
        dump(args.output,grid.to_dict())
    elif args.command=="prepare":
        grid=OccupancyGrid.from_dict(read_json(args.map));episodes=load_episodes(args.episodes)
        prepared=[];invalid=[]
        for e in episodes:
            try:prepared.append(prepare(e,grid))
            except ValueError as exc:invalid.append({"episode_id":e["episode_id"],"reason":str(exc)})
        dump(args.output,{"episodes":prepared,"invalid_episodes":invalid,"map_sha256":grid.fingerprint})
    elif args.command=="score":
        episode=read_json(args.episode)
        grid=OccupancyGrid.from_dict(read_json(args.map)) if args.map else None
        trajectory=Path(args.trajectory)
        if trajectory.suffix==".jsonl":samples=[json.loads(line) for line in trajectory.read_text().splitlines() if line.strip()]
        else:
            data=read_json(trajectory);samples=data.get("samples",data.get("pred_path")) if isinstance(data,dict) else data
        result=evaluate(episode,samples,grid,stop_called=args.stop,require_stop=not args.upstream_no_stop_required,fail_reason=args.fail_reason)
        dump(args.output,result)
        beams=([json.loads(line) for line in Path(args.beams).read_text().splitlines() if line.strip()]
               if args.beams and Path(args.beams).suffix==".jsonl" else read_json(args.beams) if args.beams else [])
        write_report(Path(args.output).with_suffix(".html"),grid,episode,result,beams)
    else:dump(args.output,aggregate(read_json(p) for p in args.results))

if __name__=="__main__":main()
