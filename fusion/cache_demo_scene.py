"""Generate exact-current-frame spatial maps for replay only, without training.

Uses the same frozen SceneModels as the original feature extraction. Display maps
are stored at the panel resolution; no feature table or classifier is modified.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from .pie_pose import read_selected_frames
from .scene_extract import SceneModels


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=Path, required=True)
    parser.add_argument('--videos', type=Path, required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    jobs = json.loads(args.jobs.read_text())
    manifest = json.loads((args.models / 'scene_models_manifest.json').read_text())
    for folder, model in manifest.items():
        for entry in model['files']:
            path = args.models / folder / entry['name']
            if digest(path) != entry['sha256']:
                raise ValueError(f'Model checksum changed: {path}')
    models = SceneModels(args.models, args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = {'purpose': 'exact-frame replay display only; not Fusion features',
              'uses_temporal_interpolation': False, 'uses_previous_frame_map': False,
              'models': manifest, 'generator_sha256': digest(__file__),
              'scene_models_source_sha256': digest(Path(__file__).with_name('scene_extract.py')),
              'storage_grid': [270, 480], 'videos': [], 'complete': False}
    for job in jobs:
        video = args.videos / f"video_{job['video_id']}.mp4"
        if digest(video) != job['video_sha256']:
            raise ValueError(f'Source video differs: {video}')
        frames = list(range(job['first_frame'], job['last_frame'] + 1))
        labels, depths, indices, batch = [], [], [], []
        decoded = []

        def process():
            maps = models.predict(batch)
            if len(maps) != len(batch):
                raise ValueError('Model batch length differs')
            for frame, (segmentation, inverse_depth) in zip(indices, maps):
                labels.append(cv2.resize(segmentation, (480, 270), interpolation=cv2.INTER_NEAREST))
                depth = cv2.resize(inverse_depth, (480, 270), interpolation=cv2.INTER_LINEAR)
                if not np.isfinite(depth).all():
                    raise ValueError('Invalid current-frame depth')
                depths.append(depth.astype(np.float16))
                decoded.append(frame)
            batch.clear()
            indices.clear()

        for frame, image in read_selected_frames(video, frames):
            indices.append(frame)
            batch.append(image)
            if len(batch) == args.batch_size:
                process()
        if batch:
            process()
        if decoded != frames:
            raise ValueError('Missing or misnumbered current-frame maps')
        destination = args.output / f"{job['video_id']}.npz"
        np.savez_compressed(destination, frames=np.asarray(decoded, np.int64),
                            segmentation=np.stack(labels), inverse_depth=np.stack(depths))
        item = {**job, 'frames': len(decoded), 'cache_sha256': digest(destination),
                'every_original_frame_present': True}
        report['videos'].append(item)
        print('DISPLAY_MAPS', json.dumps(item), flush=True)
        (args.output / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    report.update(complete=True, elapsed_seconds=time.monotonic() - started,
                  total_frames=sum(item['frames'] for item in report['videos']))
    (args.output / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    print('DISPLAY_MAPS_COMPLETE', report['total_frames'], flush=True)


if __name__ == '__main__':
    main()
