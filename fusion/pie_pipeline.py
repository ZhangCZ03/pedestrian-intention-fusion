"""Complete the fixed PIE experiment, verify checkpoints, and save local deliverables."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np
import pandas as pd
import torch

from .data import KEYS, SPLITS, build_features, fit_scalers, join_external, make_windows, read_archive
from .evaluation_expansion import ENDPOINTS, NAMES, VARIANTS, checkpoint_predictions, read_predictions, summarize
from .jaad_inputs import HEAD_COLUMNS
from .scene_extract import SCENE_COLUMNS
from .run import write_json,metrics


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(root, source):
    """Independent input/scaler audit and batched CPU reload of every test checkpoint."""
    features, run = root/'features',root/'training'
    plan = json.loads((source/'inputs/evaluation_plan.json').read_text())
    for name, expected in plan['input_sha256'].items():
        assert sha(source/'inputs'/name) == expected, name
    pose = read_archive(source/'inputs/pose_pickles.zip')
    base = pd.concat(pose.values(),ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    for group, columns in [('head',HEAD_COLUMNS),('scene',SCENE_COLUMNS)]:
        table = pd.read_csv(features/f'{group}_features.csv',dtype={'video_id':str,'ped_id':str})
        assert list(table.columns) == KEYS+columns
        np.testing.assert_array_equal(table[KEYS].to_numpy(),base[KEYS].to_numpy())
        values = table[columns].to_numpy()
        available = np.isfinite(values).all(axis=1)
        assert np.all(available | np.isnan(values).all(axis=1)), 'Partial/nonfinite modality'
        assert not available[(base.label==-1).to_numpy()].any()
        if group=='head':
            assert table.loc[available,'h_look'].between(0,1).all()
            assert (table.loc[available,'h_ok']==1).all()
        else:
            for name in ['road_fraction','sidewalk_fraction','road_visible']:
                assert table.loc[available,name].between(0,1).all()
    # Recompute normalization from only the unique frames in training windows.
    training = build_features(pose['train'],5)
    for group,columns in [('head',HEAD_COLUMNS),('scene',SCENE_COLUMNS)]:
        values,present = join_external(pose['train'],features/f'{group}_features.csv',columns)
        training.features[group],training.present[group],training.names[group] = values,present,columns
    windows = make_windows(pose['train'],10,5)
    recomputed = fit_scalers(training,windows)
    saved = json.loads((run/'scalers.json').read_text())
    for group,fields in recomputed.items():
        for name,value in fields.items():
            np.testing.assert_allclose(saved[group][name],value,rtol=1e-7,atol=1e-7)
    for split in SPLITS:
        meta = pd.read_csv(run/f'windows_{split}_rolling.csv',dtype={'video_id':str,'ped_id':str})
        assert len(meta) == plan['coverage'][split]['windows']
        assert (meta.end_frame < meta.dp).all()
        assert ((meta.end_frame-meta.start_frame)==45).all()
    fps = {v:info['fps'] for v,info in json.loads((features/'video_index.json').read_text()).items()}
    test_windows = make_windows(pose['test'],10,5,fps_by_video=fps)
    errors,cpu_errors,cpu_auc_errors = {},{},{}
    for variant in VARIANTS:
        probabilities,threshold = checkpoint_predictions(run,variant,pose['test'],test_windows,device='cuda:0')
        stored = read_predictions(run,variant)
        np.testing.assert_array_equal(stored[ENDPOINTS].to_numpy(),test_windows.metadata[ENDPOINTS].to_numpy())
        np.testing.assert_allclose(probabilities,stored.p_cross,rtol=3e-6,atol=3e-6)
        errors[variant] = float(np.max(np.abs(probabilities-stored.p_cross)))
        cpu_probabilities,_=checkpoint_predictions(run,variant,pose['test'],test_windows)
        np.testing.assert_allclose(cpu_probabilities,probabilities,rtol=1e-4,atol=1e-4)
        cpu_errors[variant]=float(np.max(np.abs(cpu_probabilities-probabilities)))
        cpu_score=metrics(stored,cpu_probabilities,threshold)
        gpu_score=metrics(stored,probabilities,threshold)
        cpu_auc_errors[variant]={key:abs(cpu_score[key]-gpu_score[key]) for key in ['track_auc','window_auc']}
        assert max(cpu_auc_errors[variant].values()) < 1e-4
        print('PIE_CHECKPOINT_RELOADED',variant,errors[variant],flush=True)
    # Real RGB crops retained at extraction provide a cross-device head check.
    from .pie_features import FrozenHead
    head = FrozenHead(source/'inputs/head_student_stage2.pt','cpu')
    from .vendor.enzo_head.rotation import euler_to_rotation
    maximum_angle_error,maximum_rotation_error,maximum_probability_error,samples=0.,0.,0.,0
    for path in sorted((features/'per_video').glob('*_head_samples.npz')):
        with np.load(path,allow_pickle=False) as archive:
            angles,probability = head.predict(list(archive['rgb']))
            expected = archive['predictions']
            maximum_angle_error = max(maximum_angle_error,float(np.max(np.abs(angles-expected[:,:3]))))
            for observed,reference in zip(angles,expected[:,:3]):
                first=euler_to_rotation(*np.radians(observed.astype(np.float64)))
                second=euler_to_rotation(*np.radians(reference.astype(np.float64)))
                cosine=(np.trace(first@second.T)-1)/2
                maximum_rotation_error=max(maximum_rotation_error,float(np.degrees(np.arccos(np.clip(cosine,-1,1)))))
            maximum_probability_error = max(maximum_probability_error,float(np.max(np.abs(probability-expected[:,3]))))
            samples += len(expected)
    # CuDNN's FP32 convolutions may use TF32 on the L40S, whereas the portable
    # CPU path does not. Audit these measured numerical differences explicitly.
    assert maximum_rotation_error < 1. and maximum_probability_error < .005
    result={'completed':True,'source_rows':len(base),'original_keys_preserved':True,
            'strict_predecision_windows':len(test_windows.metadata),'all_five_variants_same_endpoints':True,
            'all_15_checkpoints_reloaded_on_gpu_and_cpu':True,'maximum_same_device_fusion_probability_error':errors,
            'maximum_cpu_gpu_fusion_probability_error':cpu_errors,'cpu_gpu_auc_differences':cpu_auc_errors,
            'same_device_probability_tolerance':3e-6,'cpu_gpu_probability_tolerance':1e-4,
            'cpu_gpu_auc_tolerance':1e-4,'head_rotation_difference_tolerance_degrees':1.,
            'head_probability_difference_tolerance':.005,
            'normalization_recomputed_from_unique_training_window_frames':True,
            'head_real_rgb_samples_recomputed':samples,'maximum_head_angle_error_degrees':maximum_angle_error,
            'maximum_head_rotation_difference_degrees':maximum_rotation_error,
            'maximum_head_probability_error':maximum_probability_error,
            'body_and_head_input_hashes_unchanged':True,'github_updated':False}
    write_json(root/'verification.json',result)
    return result


def report(root,source):
    run=root/'training';output=root/'report';output.mkdir(exist_ok=True)
    result=json.loads((run/'results.json').read_text())
    tables={variant:read_predictions(run,variant) for variant in VARIANTS}
    thresholds={variant:result['variants'][variant]['ensemble']['validation']['threshold_selected_on_validation'] for variant in VARIANTS}
    summary,bootstrap=summarize(tables,thresholds,'box_only')
    summary.to_csv(output/'comparison.csv',index=False)
    for variant,table in tables.items():
        tracks=table.groupby(KEYS[:2],sort=True).agg(label=('label','first'),p_cross=('p_cross','mean'),windows=('p_cross','size')).reset_index()
        tracks.to_csv(output/f'pedestrians_{variant}.csv',index=False)
    full=summary.set_index('variant').loc['full_fusion'];box=summary.set_index('variant').loc['box_only']
    text=[
        '# PIE fusion results','',
        '## Scope and ownership','',
        'This is the Fusion contribution: a small Transformer learns how to combine boxes, body pose, head cues, and visual spatial context. The single-input additions below are our controlled reruns using the same pipeline; they are not the independently reported scores of other group members.','',
        '- Body: our earlier PIE extraction using official annotated pedestrian boxes and frozen YOLO pose predictions.',
        '- Head: Enzo\'s existing JAAD-trained frozen student, applied independently to PIE head crops from our poses. No PIE head fine-tuning or unshared Enzo PIE features are claimed.',
        '- Spatial: our independent frozen SegFormer/Depth Anything visual extractor, following the same approach used in our JAAD experiment. This does not reproduce Toiyob\'s unavailable training files.',
        '- Fusion: trained from scratch on PIE training windows, with three seeds (0, 1, 2) averaged at inference.','',
        '## Fixed evaluation protocol','',
        'The official original split is retained: train sets 01/02/04, validation sets 05/06, held-out test set 03. Each window contains ten real sampled points, five original video frames apart. Its last frame is strictly earlier than the original crossing_point anchor. No missing anchors or frames are invented, and no short-window expansion is needed.','',
        'All normalization uses only unique frames used by training windows. Checkpoints are chosen by validation AUC; decision thresholds are chosen from validation scores. The test split does not select settings, checkpoints, thresholds, or demonstration clips.','',
        '| Split | People | Stay / Cross | Windows |',
        '|---|---:|---:|---:|']
    audit=result['audit']
    for split in SPLITS:
        row=audit['splits'][split]['rolling_early']
        text.append(f"| {split} | {row['tracks']} | {row['stay_tracks']} / {row['cross_tracks']} | {row['windows']} |")
    text += ['',
        'The Fusion architecture is unchanged from our ten-sample JAAD setup: each feature group has a small encoder, the combined token has 64 values, and two Transformer encoder layers use four attention heads and 128-value feed-forward blocks. Mean pooling and a linear classifier produce one crossing logit, converted to a probability-like score with sigmoid. Random modality dropout is 0.15 during training. The three independently trained models are averaged; their scores are not calibrated probability estimates.','',
        '## Results on the same held-out endpoints','',
        'Pedestrian AUC first averages all eligible early-window scores for each person, then compares Cross versus Stay people. Window AUC treats windows as records. These are different metrics; overlapping windows are not independent people. Balanced accuracy below is measured over windows at the validation-selected threshold.','',
        '| Inputs in our controlled rerun | Pedestrian AUC | 95% video-cluster interval | Window AUC | Window balanced accuracy |',
        '|---|---:|---:|---:|---:|']
    for row in summary.itertuples():
        text.append(f'| {NAMES[row.variant]} | {row.track_auc:.4f} | {row.track_auc_ci_low:.3f}–{row.track_auc_ci_high:.3f} | {row.window_auc:.4f} | {row.balanced_accuracy:.2%} |')
    text += ['',f"Full fusion uses the validation-selected threshold {thresholds['full_fusion']:.4f} for the CROSS/STAY label in demonstrations; AUC itself does not depend on that threshold."]
    text += ['',f'Full fusion minus box-only pedestrian AUC: {full.paired_track_auc_delta_vs_reference:+.4f}, paired 95% video-cluster interval {full.paired_delta_ci_low:+.3f} to {full.paired_delta_ci_high:+.3f}.']
    if full.paired_delta_ci_low<=0<=full.paired_delta_ci_high:
        conclusion='The paired interval includes zero, so this experiment does not establish an AUC improvement from full fusion over box only.'
    elif full.paired_delta_ci_low>0:
        conclusion='The paired interval is above zero, supporting an AUC improvement within this held-out PIE setup. Independent splits and broader tests would be needed for a general claim.'
    else:
        conclusion='The paired interval is below zero: full fusion performs worse than box only within this held-out PIE setup.'
    text += ['',conclusion,'',
        f"Intervals use {bootstrap['requested_draws']:,} paired video-cluster bootstrap draws (seed {bootstrap['seed']}); {bootstrap['valid_draws']:,} contain both classes. They reflect resampling of this held-out set, not a complete estimate of training or population uncertainty.",'',
        '## Fixed lead-time checks','',
        'One real window per eligible person is selected at each requested lead time. Eligibility changes with the amount of available history; these subsets are not interchangeable.','',
        '| Lead time | People | Stay / Cross | Pedestrian AUC | Window AUC |',
        '|---|---:|---:|---:|---:|']
    for h in [1,2,3]:
        row=result['variants']['full_fusion']['ensemble'][f'test_{h}s']
        if row.get('windows'):
            fmt=lambda x:'undefined' if x is None else f'{x:.4f}'
            text.append(f"| {h}s | {row['tracks']} | {row['stay_tracks']} / {row['cross_tracks']} | {fmt(row['track_auc'])} | {fmt(row['window_auc'])} |")
    text += ['',
        '## Demonstrations and limits','',
        'Four distinct test-video tracks were selected from visible-face/size metadata before fusion scores: two Cross and two Stay. Prediction errors remain in the videos. Predictions use only past/current sampled feature rows. Per-frame geometry interpolation is for offline display only; road/depth panels correspond to the exact displayed source frame. These are cached-feature replays, not a live end-to-end camera system. Post-decision tail scores, where displayed, are outside the early-prediction evaluation.','',
        'PIE provides official annotated boxes here, while our JAAD experiment used its supplied detected boxes. Dataset populations, anchors, and sampling rules also differ. Absolute AUC values cannot be used to rank our model against teammates\' independently reported tables or to attribute cross-dataset changes solely to fusion.','',
        'The transferred head output is a model score, not validated PIE gaze accuracy. Relative depth is dimensionless, not physical distance. Missing head/body groups are explicitly masked rather than interpreted as measured zeros.','',
        '## Files','',
        '- `training/`: 15 checkpoints, histories, normalization, frame/window tables, and predictions.',
        '- `features/`: keyed head/spatial CSVs, extractor settings, source-video hashes and exact-frame demo maps.',
        '- `report/comparison.csv` and `report/pedestrians_*.csv`: auditable comparisons and one score per person.',
        '- `verification.json`: fresh GPU and CPU reloads of all checkpoints, input-key/scaler checks and real head-crop inference checks; numerical cross-device differences are recorded explicitly.',
        '- `demos/`: four MP4s plus scores and frame metadata.',
        '- `PIE_fusion_overview.mp4`: all four clips in their original preselected order.',
        '- `inputs/` and `source/`: inputs needed to restore the experiment and the source used. Raw PIE videos remain in the AWS cache and are not bundled.',
        '- `MANIFEST.json`: SHA-256 and size of every bundled file. No credentials, AWS keys, or raw source videos are included.','',
        'This result was saved for local review. GitHub was not updated.','']
    (output/'RESULTS.md').write_text('\n'.join(text),encoding='utf-8')
    info={'completed':True,'dataset':'PIE','github_updated':False,'primary_protocol':'crossing_point, strict before dp, 10 points, stride 5',
          'comparison':summary.to_dict(orient='records'),'bootstrap':bootstrap,'conclusion':conclusion,
          'full_fusion_fixed_horizons':{str(h):result['variants']['full_fusion']['ensemble'][f'test_{h}s'] for h in [1,2,3]}}
    write_json(root/'result_summary.json',info)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axis=plt.subplots(figsize=(10.8,5.9))
    values=summary.track_auc.to_numpy()
    axis.bar(range(5),values,color=['#9aa5b4']+['#6a8fa9']*3+['#8065ad'],width=.65,
             yerr=np.maximum(0,np.stack([values-summary.track_auc_ci_low,summary.track_auc_ci_high-values])),capsize=5)
    for i,value in enumerate(values):axis.text(i,max(value,summary.track_auc_ci_high.iloc[i])+.025,f'{value:.3f}',ha='center',fontsize=11)
    axis.set_xticks(range(5),[NAMES[x] for x in summary.variant])
    axis.set_ylim(0,1.05);axis.axhline(.5,color='#b2bac5',ls='--',lw=1)
    axis.set_ylabel('Pedestrian AUC (mean score over early windows)')
    axis.set_title('PIE Fusion: controlled input comparisons on the same test people',loc='left',pad=36)
    axis.text(0,1.035,f"{int(full.tracks)} people: {int(full.stay_tracks)} Stay / {int(full.cross_tracks)} Cross | 10 samples | Three-seed ensembles",transform=axis.transAxes,fontsize=10)
    axis.spines[['top','right']].set_visible(False);axis.grid(axis='y',alpha=.13);axis.set_axisbelow(True)
    fig.text(.09,.035,'95% video-cluster intervals. These controls are our reruns, not the independently reported scores of teammates.',fontsize=9)
    fig.subplots_adjust(left=.09,right=.98,bottom=.15,top=.80)
    for ext in ['png','svg']:fig.savefig(output/f'fusion_comparison.{ext}',dpi=180)
    plt.close(fig)
    return info


def execute(command,log):
    print('PIE_STAGE_COMMAND',json.dumps(command),flush=True)
    with log.open('a') as stream:
        subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)


def demos(root,source,videos):
    import cv2
    from .demo import DemoModel
    directory=root/'demos';directory.mkdir(exist_ok=True)
    jobs=json.loads((source/'inputs/demo_jobs.json').read_text())['jobs']
    tiles=[]
    engine=DemoModel(root/'training')
    for i,job in enumerate(jobs,1):
        name=f"{i:02d}_{'cross' if job['label'] else 'stay'}_{job['ped_id']}"
        target=directory/f'{name}.mp4'
        execute([sys.executable,'-u','-m','fusion.demo','--run',str(root/'training'),
                 '--pose',str(source/'inputs/pose_pickles.zip'),'--videos',str(videos),
                 '--maps',str(root/'features/demo_maps'),'--video',job['video_id'],'--person',job['ped_id'],
                 '--start-frame',str(job['first_frame']),'--end-frame',str(job['last_frame']),
                 '--dataset','PIE','--output',str(target)],root.parent/'logs/demos.log')
        metadata=json.loads(target.with_name(name+'_render.json').read_text())
        assert not metadata['spatial_missing_frames']
        cap=cv2.VideoCapture(str(target));fps=cap.get(cv2.CAP_PROP_FPS);count=0
        while True:
            ok,image=cap.read()
            if not ok:break
            assert image.shape==(940,1280,3)
            count+=1
        cap.release()
        assert count==job['last_frame']-job['first_frame']+1
        assert abs(fps-metadata['source_fps'])<.001
        scores=pd.read_csv(target.with_suffix('.csv'))
        for row in scores.itertuples():
            actual=engine.predict(job['video_id'],job['ped_id'],row.frame)
            assert actual is not None and abs(actual-row.p_cross)<3e-6
        tile=cv2.imread(str(target.with_suffix('.jpg')))
        tiles.append(cv2.resize(tile,(640,470)))
        metadata['decoded_output_frames']=count
        metadata['decoded_output_fps']=fps
        metadata['fresh_checkpoint_scores_verified']=True
        write_json(target.with_name(name+'_render.json'),metadata)
        print('PIE_DEMO_VERIFIED',name,count,fps,flush=True)
    cv2.imwrite(str(directory/'contact_sheet.jpg'),np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])]))
    overview(root)


def overview(root):
    """Join all preselected cases in order, without changing their predictions."""
    import cv2
    import imageio_ffmpeg
    clips=sorted((root/'demos').glob('[0-9][0-9]_*.mp4'))
    assert len(clips)==4
    concat=root/'demo_concat.txt'
    concat.write_text(''.join(f"file 'demos/{path.name}'\n" for path in clips),encoding='utf-8')
    target=root/'PIE_fusion_overview.mp4'
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','concat','-safe','0',
                    '-i',str(concat),'-c','copy','-movflags','+faststart',str(target)],check=True)
    cap=cv2.VideoCapture(str(target));fps=cap.get(cv2.CAP_PROP_FPS);count=0
    while True:
        ok,image=cap.read()
        if not ok:break
        assert image.shape==(940,1280,3);count+=1
    cap.release()
    expected=sum(json.loads(p.with_name(p.stem+'_render.json').read_text())['decoded_output_frames'] for p in clips)
    assert count==expected and abs(fps-30)<.001
    write_json(root/'demo_overview.json',{'clips':[p.name for p in clips],'order':'Original preselected order; all four cases retained',
               'decoded_frames':count,'fps':fps,'duration_seconds':count/fps,'stream_copy_no_prediction_changes':True})


def bundle(root,source):
    import platform
    import cv2
    import transformers
    import torchvision
    feature_summary=json.loads((root/'features/result_summary.json').read_text())
    feature_summary['elapsed_seconds_scope']='Final validation and concatenation only; see execution.json for the parallel extraction launcher wall time, which resumed completed video checkpoints.'
    write_json(root/'features/result_summary.json',feature_summary)
    write_json(root/'runtime_versions.json',{'python':platform.python_version(),'torch':torch.__version__,
        'torchvision':torchvision.__version__,'transformers':transformers.__version__,'opencv':cv2.__version__,
        'numpy':np.__version__,'pandas':pd.__version__,'gpu':torch.cuda.get_device_name(0),
        'cuda_runtime':torch.version.cuda,'matmul_precision':torch.get_float32_matmul_precision(),
        'cuda_matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32})
    shutil.copytree(source/'fusion',root/'source/fusion',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy(source/'run_pie_features.py',root/'source/run_pie_features.py')
    shutil.copy(source/'manage_pie.py',root/'manage_pie.py')
    shutil.copytree(source/'inputs',root/'inputs',dirs_exist_ok=True)
    shutil.copy(root/'report/RESULTS.md',root/'README.md')
    (root/'REPRODUCE.txt').write_text(
        'PIE Fusion local archive\n\n'
        'To review: open PIE_fusion_overview.mp4, read README.md, and view report/fusion_comparison.png.\n'
        'The four individual clips are in demos/.\n'
        'To check archive integrity (Python 3.11+; no extra dependencies):\n'
        '  python manage_pie.py verify\n\n'
        'To rerun inference/training, first install source/fusion/requirements-scene.txt in an isolated environment.\n'
        'Source models were trained using CUDA on an L40S; checkpoints are portable CPU tensors.\n'
        'Retraining on another device/software version may change numerical results.\n\n'
        'Retrain the same fixed protocol into a NEW output directory:\n'
        '  python manage_pie.py train --output NEW_DIRECTORY --device cuda:0\n\n'
        'Render one preselected clip using original PIE source videos:\n'
        '  python manage_pie.py demo --clip 1 --videos PIE_VIDEO_ROOT --output replay.mp4\n'
        'PIE_VIDEO_ROOT must contain set03/video_0015.mp4 (and the other selected videos).\n'
        'Existing MP4 demonstrations do not require raw videos or Python to play.\n\n'
        'Visual extraction source and pinned model manifests are archived. Frozen scene weights and raw videos\n'
        'remain on AWS. To reextract, restore the pinned models, then run source/run_pie_features.py --help\n'
        'with the archived pose, head checkpoint, manifest, and demo jobs. The compatibility launcher keeps\n'
        'Pandas CSV string-index inference consistent with the supplied pose pickle schema.\n\n'
        'No GitHub update was made for this experiment.\n',encoding='utf-8')
    files={str(p.relative_to(root)).replace('\\','/'):{'bytes':p.stat().st_size,'sha256':sha(p)}
           for p in sorted(root.rglob('*')) if p.is_file() and p != root/'MANIFEST.json'}
    write_json(root/'MANIFEST.json',{'dataset':'PIE','github_updated':False,'files':files})
    target=root.parent/'PIE_fusion_results.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as archive:
        for p in sorted(root.rglob('*')):
            if p.is_file():archive.write(p,str(p.relative_to(root)).replace('\\','/'))
    write_json(root.parent/'bundle_info.json',{'path':str(target),'bytes':target.stat().st_size,'sha256':sha(target),'files':len(files)+1})
    return target


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,required=True)
    parser.add_argument('--videos',type=Path,required=True)
    args=parser.parse_args()
    source=args.workspace/'src';root=args.workspace/'output';logs=args.workspace/'logs'
    torch.set_num_threads(2)
    state={'stage':'waiting_for_features','started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'github_updated':False}
    def stage(value):
        state['stage']=value;write_json(args.workspace/'pipeline_status.json',state);print('PIE_STAGE',value,flush=True)
    try:
        stage('waiting_for_features')
        while not (root/'features/COMPLETE').exists():
            job=json.loads((args.workspace/'features_job.json').read_text())
            try:os.kill(job['pid'],0)
            except ProcessLookupError:raise RuntimeError('Feature extraction stopped before completion; see features.log')
            time.sleep(5)
        stage('training')
        if not (root/'training/results.json').exists():
            execute([sys.executable,'-u','-m','fusion.run','--input',str(source/'inputs/pose_pickles.zip'),
                     '--output',str(root/'training'),'--head',str(root/'features/head_features.csv'),
                     '--head-features',','.join(HEAD_COLUMNS),'--head-provenance','Independent PIE application of frozen JAAD-trained Enzo student',
                     '--scene',str(root/'features/scene_features.csv'),'--scene-features',','.join(SCENE_COLUMNS),
                     '--scene-provenance','Independent frozen visual segmentation and relative depth; no manual scene labels',
                     '--video-index',str(root/'features/video_index.json'),'--dataset','PIE','--device','cuda:0',
                     '--length','10','--stride','5','--seeds','0','1','2','--epochs','40','--patience','6',
                     '--batch-size','128','--threads','2'],logs/'training.log')
        assert json.loads((root/'training/results.json').read_text()).get('run_finished'), 'Training incomplete'
        stage('verifying_checkpoints_and_inputs');verify(root,source)
        stage('writing_report');report(root,source)
        stage('rendering_and_verifying_demos');demos(root,source,args.videos)
        stage('packaging');target=bundle(root,source)
        state['bundle']=str(target);state['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
        stage('complete')
    except Exception as error:
        state['error']=repr(error);stage('failed');raise


if __name__=='__main__':main()
