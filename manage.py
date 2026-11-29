"""Portable archive entry point. Run `python manage.py info` to get started."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import uuid
import zipfile

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / 'artifacts'
REPO = 'ZhangCZ03/pedestrian-intention-fusion'
TAG = 'archive-2026-11-29'
EXAMPLES = {'0085': '0_85_460b', '0313': '0_313_2452b',
            '0008': '0_8_44b', '0237': '0_237_1833b'}


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def assets():
    return json.loads((ROOT / 'metadata/assets.json').read_text(encoding='utf-8'))['assets']


def bounded(root, name):
    """Resolve a ZIP/manifest member within an intended extraction directory."""
    relative = PurePosixPath(name.replace('\\', '/'))
    if (relative.is_absolute() or '..' in relative.parts or not relative.parts
            or any(':' in part for part in relative.parts)):
        raise ValueError(f'Unsafe archive path: {name}')
    base = root.resolve()
    target = (base / Path(*relative.parts)).resolve()
    if not target.is_relative_to(base) or target == base:
        raise ValueError(f'Archive path leaves its destination: {name}')
    return target


def verify_members(folder):
    json_manifest = folder / 'MANIFEST.json'
    if json_manifest.is_file():
        entries = json.loads(json_manifest.read_text(encoding='utf-8'))['files']
        if not entries:
            raise ValueError('Empty checksum manifest')
        for name, entry in entries.items():
            path = bounded(folder, name)
            if (not path.is_file() or path.stat().st_size != entry['bytes']
                    or sha256(path) != entry['sha256']):
                raise ValueError(f'Restored file checksum failed: {name}')
        return len(entries)
    manifest = folder / 'SHA256SUMS.txt'
    if not manifest.is_file():
        raise ValueError('The restored archive has no SHA256SUMS.txt')
    lines = manifest.read_text(encoding='utf-8').splitlines()
    if not lines:
        raise ValueError('Empty checksum manifest')
    for line in lines:
        expected, name = line.split('  ', 1)
        path = bounded(folder, name)
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f'Restored file checksum failed: {name}')
    return len(lines)


def restore(archive):
    archive = Path(archive).resolve()
    if not archive.is_file():
        raise ValueError(f'Archive not found: {archive}')
    digest = sha256(archive)
    matches = [item for item in assets() if item['sha256'] == digest]
    if len(matches) != 1:
        raise ValueError('This ZIP does not match either saved result archive. Check metadata/assets.json.')
    item = matches[0]
    if archive.stat().st_size != item['bytes']:
        raise ValueError('Archive size differs from the saved version')
    ARTIFACTS.mkdir(exist_ok=True)
    destination = bounded(ARTIFACTS, item['destination'])
    manifest_name = item.get('manifest', 'SHA256SUMS.txt')
    if destination.exists():
        with zipfile.ZipFile(archive) as source:
            expected_manifest = source.read(manifest_name)
        existing_manifest = bounded(destination, manifest_name)
        if not existing_manifest.is_file() or existing_manifest.read_bytes() != expected_manifest:
            raise ValueError('The existing restored directory is from a different archive. Move it aside before restoring this version.')
        count = verify_members(destination)
        print(f'Already restored and verified: {destination} ({count} checksums)')
        return
    staging = bounded(ARTIFACTS, '.restore-' + uuid.uuid4().hex)
    staging.mkdir()
    with zipfile.ZipFile(archive) as source:
        members = source.infolist()
        targets = [bounded(staging, member.filename) for member in members]
        if len({str(p).casefold() for p in targets}) != len(targets):
            raise ValueError('Duplicate archive paths')
        for member in members:
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError('Archive symlinks are not supported')
        for member, target in zip(members, targets):
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(member) as src, target.open('wb') as dst:
                shutil.copyfileobj(src, dst)
    count = verify_members(staging)
    # Both resolved paths have been checked within ARTIFACTS, and destination is new.
    if not staging.resolve().is_relative_to(ARTIFACTS.resolve()) or destination.exists():
        raise ValueError('Restore destination changed during extraction')
    staging.rename(destination)
    print(f'Restored and verified: {destination} ({count} checksums)')


def download(kind):
    if shutil.which('gh') is None:
        raise ValueError('Install/sign in to GitHub CLI, or manually download Release assets and use restore.')
    directory = ROOT / 'downloads'
    directory.mkdir(exist_ok=True)
    selected = [item for item in assets() if kind == 'all' or item['kind'] == kind]
    for item in selected:
        archive = directory / item['name']
        if not archive.exists():
            subprocess.run(['gh', 'release', 'download', item.get('release_tag', TAG), '--repo', REPO,
                            '--pattern', item['name'], '--dir', str(directory)], check=True)
        restore(archive)


def run_module(module, arguments):
    subprocess.run([sys.executable, '-m', module, *map(str, arguments)], cwd=ROOT, check=True)


def jaad():
    directory = ARTIFACTS / 'jaad-fusion'
    if not (directory / 'training/results.json').is_file():
        raise ValueError('Restore JAAD_fusion_results.zip first; see docs/RUN.md.')
    return directory


def verify():
    base = jaad()
    run_module('fusion.verify_jaad', [
        '--pose', base / 'inputs/pose_pickles.zip',
        '--head', base / 'inputs/head_features.csv',
        '--scene', base / 'scene',
        '--video-index', base / 'metadata/video_index.json',
        '--run', base / 'training', '--output', base / 'verification_portable.json'])


def demo(args):
    base = jaad()
    settings = ROOT / 'settings.local.json'
    local = json.loads(settings.read_text(encoding='utf-8')) if settings.exists() else {}
    videos = args.videos or os.environ.get('JAAD_VIDEOS') or local.get('jaad_videos')
    if not videos or not Path(videos).is_dir():
        raise ValueError('Provide --videos with the original JAAD_clips folder; see docs/RUN.md.')
    person = args.person or EXAMPLES.get(args.video)
    if not person:
        raise ValueError('Provide --person for a video outside the four prepared examples.')
    options = ['--run', base / 'training', '--pose', base / 'inputs/pose_pickles.zip',
               '--videos', Path(videos).resolve(), '--maps', base / 'scene/demo_maps_fullfps',
               '--video', args.video, '--person', person,
               '--output', base / 'demos' / f'replay_{args.video}_{person}.mp4', '--show']
    if not args.save:
        options.append('--no-save')
    run_module('fusion.demo', options)


def train(args):
    base = jaad()
    output = (args.output or ARTIFACTS / 'retrained-jaad').resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Choose a new empty output directory; saved experiments will not be overwritten.')
    run_module('fusion.run', [
        '--input', base / 'inputs/pose_pickles.zip',
        '--head', base / 'inputs/head_features.csv',
        '--head-features', 'h_yaw_n,h_pitch_n,h_roll_n,h_look,h_dyaw,h_ok',
        '--head-provenance', 'Enzo shared JAAD stage-2 head features; original splits retained',
        '--scene', base / 'scene/scene_features.csv',
        '--scene-features', 'road_fraction,sidewalk_fraction,signed_road_distance_h,road_visible,relative_nearness,relative_depth_spread',
        '--scene-provenance', 'Independent frozen visual extractor; relative depth; no manual scene labels',
        '--video-index', base / 'metadata/video_index.json', '--output', output,
        '--length', '10', '--stride', '5', '--epochs', args.epochs, '--seeds', '0', '1', '2'])


def info():
    print('JAAD and PIE Fusion archive | 2026-11-29')
    print('Read README.md; videos are in demos/; English guides are in docs/.')
    for item in assets():
        directory = ARTIFACTS / item['destination']
        print(f"{item['kind']}: {'restored' if directory.is_dir() else 'not restored'} | {item['name']}")
    print('JAAD: runnable prototype; team evaluation alignment is still pending.')
    print('PIE: Fusion complete; 557 test people. Pedestrian AUC: full 0.828, box only 0.903.')
    print('The current PIE full-fusion model underperforms its controlled box-only baseline on pedestrian AUC.')


def verify_pie():
    base = ARTIFACTS / 'pie-fusion'
    if not (base / 'MANIFEST.json').is_file():
        raise ValueError('Restore PIE_fusion_results.zip first; see docs/PIE_FUSION.md.')
    print(f'Verified {verify_members(base)} PIE archive member checksums.')


def expand(args):
    base = jaad()
    output = (args.output or ARTIFACTS / 'jaad-expanded-evaluation').resolve()
    options = ['--base', base, '--output', output]
    if args.prepare_only:
        options.append('--prepare-only')
    run_module('fusion.expansion_pipeline', options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('info', help='Show saved work and restoration status')
    restore_parser = sub.add_parser('restore', help='Verify and restore one saved result ZIP')
    restore_parser.add_argument('--archive', type=Path, required=True)
    download_parser = sub.add_parser('download', help='Download private Release assets using your GitHub login, then restore')
    download_parser.add_argument('--kind', choices=['jaad', 'pie', 'pie-fusion', 'expanded', 'all'], default='jaad')
    sub.add_parser('verify', help='Check JAAD feature integrity and reproduce all saved test predictions')
    sub.add_parser('verify-pie', help='Check every restored PIE Fusion file against its recorded hash')
    demo_parser = sub.add_parser('demo', help='Open the saved Fusion models on a prepared example')
    demo_parser.add_argument('--video', default='0085')
    demo_parser.add_argument('--person')
    demo_parser.add_argument('--videos')
    demo_parser.add_argument('--save', action='store_true')
    train_parser = sub.add_parser('train', help='Repeat the five internal comparisons in a new output directory')
    train_parser.add_argument('--output', type=Path)
    train_parser.add_argument('--epochs', type=int, default=40)
    expand_parser = sub.add_parser('expand', help='Run the fixed short-window expansion and frozen-model diagnostics')
    expand_parser.add_argument('--output', type=Path)
    expand_parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    try:
        if args.command == 'info':
            info()
        elif args.command == 'restore':
            restore(args.archive)
        elif args.command == 'download':
            download(args.kind)
        elif args.command == 'verify':
            verify()
        elif args.command == 'verify-pie':
            verify_pie()
        elif args.command == 'demo':
            demo(args)
        elif args.command == 'train':
            train(args)
        elif args.command == 'expand':
            expand(args)
    except (ValueError, OSError, subprocess.CalledProcessError, zipfile.BadZipFile) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
