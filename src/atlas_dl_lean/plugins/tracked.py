"""Explicitly requested local evaluator. Never run from a certificate, project file or replay."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

from ..core.documents import loads, metric_parts
from ..core.integrity import PRIVATE, digest, local, require
from ..core.ledger import track_eval


def execute(args):
    root = args.project.absolute()
    argv = args.argv[1:] if args.argv and args.argv[0]=="--" else args.argv
    require(argv, "supply an explicit local evaluation command after --")
    cfg = local(root,args.config)
    config = loads(cfg.read_bytes())
    require(type(config) is dict, "configuration must be an object")
    config_sha = digest(cfg)
    name, sep, pointer = args.metric.partition("#")
    out = root/name
    require(sep and pointer and name and not Path(name).is_absolute() and out.resolve()==out
            and out.is_relative_to(root) and not any(p.startswith(".") for p in Path(name).parts)
            and not PRIVATE.search(name) and not out.exists() and not out.is_symlink(),
            "supply a new project-local metric file and field as file.json#field")
    fields = metric_parts(pointer)
    try:
        with track_eval(root,panel=args.panel,config=dict(config=config,argv=argv,metric=args.metric)) as result:
            completed = subprocess.run(argv,cwd=root,check=False,stdout=sys.stderr)
            if completed.returncode != 0:
                raise subprocess.CalledProcessError(completed.returncode,"local evaluator")
            require(digest(local(root,args.config))==config_sha, "configuration modified by evaluator")
            value = loads(local(root,name).read_bytes())
            for key in fields:
                if isinstance(value,list):
                    require(key.isdecimal() and str(int(key))==key, "invalid metric index")
                    value = value[int(key)]
                else:
                    value = value[key]
            result["metric"]=value
    except subprocess.CalledProcessError as error:
        return dict(status="fail",exit_code=error.returncode,verified=False,detail="recorded failed evaluation")
    return dict(status="pass",verified=False, **result)
