"""Evaluator-only measured base trajectory sidecar; never exposed as policy state."""
import json
from pathlib import Path
from .grid import xy
from .metrics import evaluate

class NavigationRecorder:
    def __init__(self, episode, grid, directory):
        self.episode=dict(episode);self.grid=grid;self.directory=Path(directory)
        self.directory.mkdir(parents=True,exist_ok=True)
        if (self.directory/"trajectory.jsonl").exists():
            raise FileExistsError("navigation attempt directory must be new")
        self.samples=[];self.result=None;self.beams=[]
        self.file=(self.directory/"trajectory.jsonl").open("x")
        (self.directory/"episode.json").write_text(json.dumps(self.episode,indent=2))
        if grid is not None:(self.directory/"map.json").write_text(json.dumps(grid.to_dict()))

    def observe(self, pose, sim_time, *, collision=None):
        if self.result is not None: return
        p=list(pose)
        xy(p)
        row={"position":p,"sim_time":float(sim_time)}
        if collision is not None: row["collision"]=bool(collision)
        if self.samples and row["sim_time"]==self.samples[-1]["sim_time"]:
            if row["position"]!=self.samples[-1]["position"]:raise ValueError("pose changed without a simulation tick")
            return
        self.samples.append(row);self.file.write(json.dumps(row)+"\n");self.file.flush()

    def record_beams(self, paths, selected_index, sim_time):
        if self.result is not None: raise RuntimeError("episode ended")
        checked=[[list(xy(p)) for p in path] for path in paths]
        if not 0<=selected_index<len(checked):raise ValueError("invalid selected beam")
        self.beams.append({"paths":checked,"selected_index":selected_index,"sim_time":float(sim_time)})
        with (self.directory/"planned-beams.jsonl").open("a") as out:
            out.write(json.dumps({"paths":checked,"selected_index":selected_index,"sim_time":float(sim_time)})+"\n")

    def finish(self, reason, *, stop_called=False, invalid_reason=None):
        if self.result is None:
            self.file.close()
            self.result=evaluate(self.episode,self.samples,self.grid,stop_called=stop_called,fail_reason=reason)
            if invalid_reason or reason in ("reset_without_stop","closed_without_stop"):
                self.result["validity"]="invalid"
                self.result["issues"].append(invalid_reason or reason)
                for key in ("SR","OSR","SPL","SoftSPL","nDTW","sDTW","CLS"):
                    self.result[key]=None
            (self.directory/"navigation-metrics.json").write_text(json.dumps(self.result,indent=2,allow_nan=False))
            from .report import write_report
            write_report(self.directory/"navigation-trajectory.html",self.grid,self.episode,self.result,self.beams)
        return self.result
