"""Run the unchanged per-video extractor in two isolated, disjoint worker processes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import pandas as pd
import torch

from .data import read_archive
from .pie_dataset import json_write
from .pie_features import FrozenHead, digest, process_video, run
from .scene_extract import SceneModels


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,required=True)
    parser.add_argument('--worker',type=int)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    root=args.workspace;source=root/'src'
    settings=argparse.Namespace(pose=source/'inputs/pose_pickles.zip',manifest=source/'inputs/manifest.json',
        head=source/'inputs/head_student_stage2.pt',models=Path('/home/ubuntu/jaad_fusion_work/models'),
        videos=Path('/opt/dlami/nvme/pie_fusion_cache/videos'),demo_jobs=source/'inputs/demo_jobs.json',
        output=root/'output/features',device='cuda:0',batch_size=8,threads=2)
    # Schema-only compatibility, matching the sequential launcher.
    pd.options.future.infer_string=False
    torch.set_num_threads(2);cv2.setNumThreads(1)
    configuration=json.loads((settings.output/'extraction_config.json').read_text())
    assert digest(Path(__file__).with_name('pie_features.py'))==configuration['extractor_sha256']
    config_id=hashlib.sha256(json.dumps(configuration,sort_keys=True).encode()).hexdigest()
    if args.worker is not None:
        assert 0<=args.worker<args.workers
        manifest=json.loads(settings.manifest.read_text());info={v['video_id']:v for v in manifest['videos']}
        tables=read_archive(settings.pose)
        base=pd.concat(tables.values(),ignore_index=True)
        groups=list(base.groupby('video_id',sort=True))
        scenes=SceneModels(settings.models,settings.device);head=FrozenHead(settings.head,settings.device)
        jobs={job['video_id']:job for job in configuration['demo_jobs']}
        for index,(video,table) in enumerate(groups):
            if index%args.workers!=args.worker:continue
            key=video.replace('/','__');checkpoint=settings.output/'per_video'/f'{key}.json'
            if checkpoint.exists():
                item=json.loads(checkpoint.read_text());assert item['config_id']==config_id
                for group in ['head','scene']:
                    assert digest(checkpoint.with_name(f'{key}_{group}.csv'))==item[group+'_sha256']
                continue
            process_video(video,table.sort_values(['video_id','ped_id','frame']).reset_index(drop=True),
                          info[video],jobs.get(video),settings,head,scenes,config_id,[])
        return
    children=[];started=time.monotonic()
    for worker in range(args.workers):
        command=[sys.executable,'-u','-m','fusion.pie_parallel','--workspace',str(root),
                 '--workers',str(args.workers),'--worker',str(worker)]
        with (root/f'logs/features_worker{worker}.log').open('a') as log:
            children.append(subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT))
    while any(child.poll() is None for child in children):
        for child in children:
            if child.poll() not in [None,0]:
                for other in children:
                    if other.poll() is None:other.terminate()
                raise RuntimeError('Parallel visual extraction failed; inspect worker logs')
        items=[json.loads(path.read_text()) for path in (settings.output/'per_video').glob('*.json')]
        assert all(item['config_id']==config_id for item in items)
        json_write(settings.output/'progress.json',{'done':False,'videos':len(items),'total_videos':53,
                   'rows':sum(v['rows'] for v in items),'total_rows':configuration['row_count'],
                   'head_available_rows':sum(v['head_available'] for v in items),
                   'scene_available_rows':sum(v['scene_available'] for v in items),
                   'parallel_workers':args.workers,'elapsed_seconds_this_launcher':time.monotonic()-started})
        time.sleep(5)
    assert all(child.wait()==0 for child in children)
    # The original extractor validates every config/hash, concatenates all rows,
    # checks exact original identities, and writes the same final feature schema.
    run(settings)
    json_write(settings.output/'execution.json',{'workers':args.workers,'launcher_sha256':digest(__file__),
               'per_video_extractor_unchanged':True,'elapsed_seconds_parallel_launcher':time.monotonic()-started,
               'pandas_compatibility':'future.infer_string=False; numerical preprocessing unchanged'})


if __name__=='__main__':main()
