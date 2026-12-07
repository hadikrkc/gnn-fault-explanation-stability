"""Run the published pipeline without remote credentials."""
from pathlib import Path
import argparse
from thesis.config import make_config
from thesis.pipeline import run_all, archive
from thesis.outputs import render_rq

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scale',choices=['smoke','pilot','full'],default='smoke')
    p.add_argument('--output',type=Path,default=Path('runs/reproduction/thesis_results'))
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    cfg=make_config(args.scale,out_dir=args.output.resolve(),feeder_dir=root/'feeders/ieee123')
    state=run_all(cfg)
    for rq in range(1,8):render_rq(rq,cfg,state['tables'],state['feeder'])
    print(archive(cfg,sources=[root/'src/thesis',root/'feeders/ieee123']))

if __name__=='__main__':main()
