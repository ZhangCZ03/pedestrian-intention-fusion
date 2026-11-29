"""Extract our PIE head/spatial inputs with frozen models and original pose keys.

The upstream head student was trained on JAAD, not PIE. Binary outcome labels are
used only to skip irrelevant records; neither labels nor event points enter a
visual encoder. Missing groups retain their original row identities.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd

from .data import KEYS, read_archive
from .head_visual import head_region
from .jaad_inputs import HEAD_COLUMNS, RAW_HEAD_COLUMNS, head_features
from .pie_dataset import json_write
from .pie_pose import read_selected_frames
from .scene_extract import SCENE_COLUMNS, SceneModels, spatial_features


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def enhance(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=3., tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def head_input(image, row, min_pixels=4.):
    """Square RGB crop, using native-resolution geometry and the upstream context."""
    region = head_region(image, row)
    if region is None:
        return None, 0., 'unavailable'
    pixels = float(region['size'])
    usable = region['source'] == 'face_keypoints' and pixels >= min_pixels
    if not usable:
        return None, pixels, region['source']
    crop = region['crop']
    mode = cv2.INTER_LINEAR if crop.shape[0] < 64 else cv2.INTER_AREA
    crop = cv2.resize(crop, (64, 64), interpolation=mode)
    return np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)), pixels, region['source']


class FrozenHead:
    def __init__(self, checkpoint, device):
        import torch
        from .vendor.enzo_head.student import HeadStudent
        self.torch, self.device = torch, device
        self.model = HeadStudent().eval().to(device)
        self.model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=True)

    def predict(self, crops):
        from .vendor.enzo_head.student import to_tensor
        from .vendor.enzo_head.rotation import compute_euler
        torch = self.torch
        with torch.inference_mode():
            rotation, looking = self.model(to_tensor(np.stack(crops)).to(self.device))
            angles = compute_euler(rotation) * (180 / np.pi)
            probability = torch.sigmoid(looking)
        return angles.cpu().numpy(), probability.cpu().numpy()


def run(args):
    import torch
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    manifest = json.loads(args.manifest.read_text())
    tables = read_archive(args.pose)
    base = pd.concat(tables.values(), ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    if base.duplicated(KEYS).any():
        raise ValueError('Duplicate pose identities')
    model_manifest = json.loads((args.models / 'scene_models_manifest.json').read_text())
    for folder, model in model_manifest.items():
        for entry in model['files']:
            if digest(args.models / folder / entry['name']) != entry['sha256']:
                raise ValueError('Frozen scene model differs from pinned manifest')
    configuration = {
        'dataset': 'PIE', 'pose_sha256': digest(args.pose),
        'head_checkpoint_sha256': digest(args.head), 'head_training_dataset': 'JAAD only; no PIE fine-tuning',
        'head_architecture_source_sha256': digest(Path(__file__).parent / 'vendor/enzo_head/student.py'),
        'head_rotation_source_sha256': digest(Path(__file__).parent / 'vendor/enzo_head/rotation.py'),
        'head_geometry_source_sha256': digest(Path(__file__).with_name('head_visual.py')),
        'extractor_sha256': digest(__file__),
        'scene_source_sha256': digest(Path(__file__).with_name('scene_extract.py')),
        'scene_models': model_manifest, 'head_input': '64x64 RGB; native-frame CLAHE, face-keypoint square with 1.3 context',
        'minimum_head_pixels': 4., 'minimum_keypoint_confidence': .3,
        'head_inference': 'FP32 frozen eval', 'scene_inference': 'FP16 autocast on CUDA; otherwise FP32',
        'feature_grid': [360, 640], 'depth_units': 'relative dimensionless inverse depth, not metres',
        'irrelevant_policy': 'Keep every source row; skip visual inference for label -1 and mask head/scene',
        'row_count': len(base), 'demo_jobs': json.loads(args.demo_jobs.read_text())['jobs']}
    config_id = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    per_video = args.output / 'per_video';per_video.mkdir(exist_ok=True)
    config_file = args.output / 'extraction_config.json'
    if config_file.exists() and json.loads(config_file.read_text()) != configuration:
        raise ValueError('Output was produced with different extraction settings')
    json_write(config_file, configuration)
    scenes = SceneModels(args.models, args.device)
    head = FrozenHead(args.head, args.device)
    jobs = {job['video_id']: job for job in configuration['demo_jobs']}
    video_info = {item['video_id']: item for item in manifest['videos']}
    grouped = {video: rows.reset_index(drop=True) for video, rows in base.groupby('video_id', sort=True)}
    pending = list(grouped)
    completed, started = [], time.monotonic()
    while pending:
        ready = []
        for video in pending:
            key = video.replace('/', '__')
            checkpoint = per_video / f'{key}.json'
            if checkpoint.exists():
                item = json.loads(checkpoint.read_text())
                if item['config_id'] != config_id:
                    raise ValueError('Per-video checkpoint uses different settings')
                for group in ['head', 'scene']:
                    if digest(per_video / f'{key}_{group}.csv') != item[group + '_sha256']:
                        raise ValueError('Per-video feature checkpoint changed')
                completed.append(item);ready.append(video)
            elif (args.videos / f'{video}.mp4').is_file():
                process_video(video, grouped[video], video_info[video], jobs.get(video), args, head, scenes, config_id, completed)
                ready.append(video)
                break
        for video in ready:
            pending.remove(video)
        progress = {'done': not pending, 'videos': len(completed), 'total_videos': len(grouped),
                    'rows': sum(item['rows'] for item in completed), 'total_rows': len(base),
                    'eligible_visual_rows': sum(item['binary_rows'] for item in completed),
                    'head_available_rows': sum(item['head_available'] for item in completed),
                    'scene_available_rows': sum(item['scene_available'] for item in completed),
                    'elapsed_seconds': time.monotonic() - started}
        json_write(args.output / 'progress.json', progress)
        if not ready and pending:
            status_path = args.videos / 'download_status.json'
            if status_path.exists():
                status = json.loads(status_path.read_text())
                if len(status['completed']) + len(status['failed']) == 53 and status['failed']:
                    raise RuntimeError('Source video downloads failed: ' + str(status['failed']))
            time.sleep(2)
    for group, columns in [('head', HEAD_COLUMNS), ('scene', SCENE_COLUMNS)]:
        pieces = [pd.read_csv(per_video / f"{video.replace('/', '__')}_{group}.csv", dtype={'video_id': str, 'ped_id': str}) for video in grouped]
        output = pd.concat(pieces, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
        pd.testing.assert_frame_equal(output[KEYS], base[KEYS], check_dtype=False)
        if set(output.columns) != set(KEYS + columns):
            raise ValueError('Output feature schema differs')
        output.to_csv(args.output / f'{group}_features.csv', index=False)
    source_index = {item['video_id']: {key: item[key] for key in ['fps', 'frames', 'width', 'height', 'video_sha256']} for item in completed}
    json_write(args.output / 'video_index.json', source_index)
    summary = {'done': True, 'dataset': 'PIE', 'rows': len(base), 'videos': len(completed),
               'head_available': sum(item['head_available'] for item in completed),
               'scene_available': sum(item['scene_available'] for item in completed),
               'unique_visual_frames': sum(item['visual_frames'] for item in completed),
               'elapsed_seconds': time.monotonic() - started, 'configuration': configuration,
               'head_csv_sha256': digest(args.output / 'head_features.csv'),
               'scene_csv_sha256': digest(args.output / 'scene_features.csv'),
               'all_source_keys_preserved': True, 'source_video_count': len(source_index)}
    json_write(args.output / 'result_summary.json', summary)
    (args.output / 'COMPLETE').write_text('All requested PIE head and spatial features complete.\n')
    print('PIE_FEATURES_COMPLETE', json.dumps({key: summary[key] for key in ['rows','videos','head_available','scene_available','unique_visual_frames','elapsed_seconds']}), flush=True)


def process_video(video, table, info, job, args, head, scenes, config_id, completed):
    path = args.videos / f'{video}.mp4'
    cap = cv2.VideoCapture(str(path))
    fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if not fps or max(table.frame) >= count or (width, height) != (info['width'], info['height']):
        raise ValueError(f'Source-video geometry/frame mismatch: {video}')
    required = table.loc[table.label.isin([0, 1])]
    frame_groups = dict(tuple(required.groupby('frame', sort=True)))
    cache_frames = list(range(job['first_frame'], job['last_frame'] + 1)) if job else []
    cache_set = set(cache_frames)
    wanted = sorted(set(frame_groups) | cache_set)
    scene_values = np.full((len(table), len(SCENE_COLUMNS)), np.nan, np.float32)
    raw_head = table[KEYS].copy()
    for column in RAW_HEAD_COLUMNS[3:]:raw_head[column] = 0.
    detail = table[KEYS].copy();detail['head_source'] = 'irrelevant_or_unavailable'
    buffer, buffer_keys, batch, batch_frames = [], [], [], []
    cached_labels, cached_depth, cached_indices = [], [], []
    samples, sample_keys, sample_predictions = [], [], []

    def flush_head():
        if not buffer:return
        angles, probability = head.predict(buffer)
        if not np.isfinite(angles).all() or not np.isfinite(probability).all():
            raise ValueError('Non-finite frozen-head output')
        for i in range(min(3 - len(samples), len(buffer))):
            samples.append(buffer[i].copy())
            sample_keys.append([video, str(table.loc[buffer_keys[i][0], 'ped_id']), int(table.loc[buffer_keys[i][0], 'frame'])])
            sample_predictions.append([*angles[i].tolist(), float(probability[i])])
        for i, (index, pixels) in enumerate(buffer_keys):
            raw_head.loc[index, ['h_pitch','h_yaw','h_roll','h_look','h_ok','h_px']] = [*angles[i].tolist(), float(probability[i]), 1., pixels]
        buffer.clear();buffer_keys.clear()

    def flush_batch():
        maps = scenes.predict(batch)
        for frame, image, (labels, depth) in zip(batch_frames, batch, maps):
            people = frame_groups.get(frame)
            if people is not None:
                enhanced = enhance(image)
                for row in people.itertuples():
                    values = spatial_features(labels, depth, [row.x1,row.y1,row.x2,row.y2])
                    scene_values[row.Index] = [values[column] for column in SCENE_COLUMNS]
                    crop, pixels, source = head_input(enhanced, row)
                    detail.loc[row.Index, 'head_source'] = source
                    raw_head.loc[row.Index, 'h_px'] = pixels
                    if crop is not None:
                        buffer.append(crop);buffer_keys.append((row.Index,pixels))
                    if len(buffer) == 512:flush_head()
            if frame in cache_set:
                cached_indices.append(frame)
                cached_labels.append(cv2.resize(labels,(480,270),interpolation=cv2.INTER_NEAREST))
                cached_depth.append(cv2.resize(depth,(480,270),interpolation=cv2.INTER_LINEAR).astype(np.float16))
        batch.clear();batch_frames.clear()

    for frame, image in read_selected_frames(path, wanted):
        batch.append(image);batch_frames.append(frame)
        if len(batch) == args.batch_size:flush_batch()
    if batch:flush_batch()
    flush_head()
    head_table = head_features(raw_head)
    scene_table = table[KEYS].copy()
    for i, column in enumerate(SCENE_COLUMNS):scene_table[column] = scene_values[:, i]
    key = video.replace('/','__');directory = args.output / 'per_video'
    hp, sp = directory/f'{key}_head.csv',directory/f'{key}_scene.csv'
    head_table.to_csv(hp,index=False);scene_table.to_csv(sp,index=False)
    detail = detail.merge(raw_head,on=KEYS,validate='one_to_one')
    detail.to_csv(directory/f'{key}_head_details.csv',index=False)
    if samples:
        np.savez_compressed(directory/f'{key}_head_samples.npz', rgb=np.stack(samples),
                            keys=np.asarray(sample_keys, dtype=str), predictions=np.asarray(sample_predictions))
    if job:
        if cached_indices != cache_frames:raise ValueError('Demo cache has missing original frames')
        target = args.output / 'demo_maps' / f'{video}.npz';target.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(target, frames=np.asarray(cached_indices,np.int64),
                            segmentation=np.stack(cached_labels), inverse_depth=np.stack(cached_depth))
    item={'config_id':config_id,'video_id':video,'rows':len(table),'binary_rows':len(required),
          'head_available':int((raw_head.h_ok==1).sum()),'scene_available':int(np.isfinite(scene_values).all(axis=1).sum()),
          'visual_frames':len(wanted),'fps':fps,'frames':count,'width':width,'height':height,
          'video_sha256':digest(path),'head_sha256':digest(hp),'scene_sha256':digest(sp),
          'cached_demo_frames':len(cached_indices)}
    json_write(directory/f'{key}.json',item);completed.append(item)
    print('PIE_FEATURE_VIDEO',json.dumps(item),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pose',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--head',type=Path,required=True)
    parser.add_argument('--models',type=Path,required=True)
    parser.add_argument('--videos',type=Path,required=True)
    parser.add_argument('--demo-jobs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--threads',type=int,default=2)
    run(parser.parse_args())


if __name__=='__main__':main()
