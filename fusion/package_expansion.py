"""Package the separate expanded evaluation with checksums and English reports."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile


def package(root):
    root = Path(root).resolve()
    summary = json.loads((root / 'expansion_summary.json').read_text())
    verification = json.loads((root / 'short_window_verification.json').read_text())
    if not summary.get('completed') or not verification.get('verified'):
        raise ValueError('Complete and verify the expanded evaluation before packaging')
    files = []
    for name in ['evaluation_plan.json', 'expansion_summary.json', 'short_window_verification.json', 'verification.json']:
        path = root / name
        if path.exists():
            files.append((path, name))
    for directory in ['analysis', 'report', 'short_window_training']:
        for path in sorted((root / directory).rglob('*')):
            if path.is_file() and path.suffix in ['.json','.csv','.pt','.npz','.txt','.md','.png','.svg']:
                files.append((path, path.relative_to(root).as_posix()))
    for path in sorted(Path(__file__).parent.iterdir()):
        if path.is_file() and path.suffix in ['.py', '.txt']:
            files.append((path, 'code/fusion/' + path.name))
    checks = []
    destination = root / 'JAAD_expanded_evaluation.zip'
    with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for path, name in files:
            raw = path.read_bytes()
            if re.search(r'[\u3400-\u9fff]', name):
                raise ValueError('Publication filenames must be English')
            if path.suffix in ['.py','.txt','.md','.json','.csv','.svg']:
                if re.search(r'[\u3400-\u9fff]', raw.decode('utf-8-sig')):
                    raise ValueError(f'Publication text must be English: {name}')
                if re.search(rb'-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----|(?:AKIA|ASIA)[A-Z0-9]{16}|gh[pousr]_[A-Za-z0-9]{24,}', raw):
                    raise ValueError(f'Possible credential material in {name}')
            checks.append(f'{hashlib.sha256(raw).hexdigest()}  {name}')
            archive.writestr(name, raw, compress_type=zipfile.ZIP_STORED if path.suffix in ['.npz','.png'] else zipfile.ZIP_DEFLATED)
        archive.writestr('SHA256SUMS.txt', '\n'.join(checks) + '\n')
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise ValueError('Expansion archive CRC check failed')
        for line in archive.read('SHA256SUMS.txt').decode().splitlines():
            expected, name = line.split('  ', 1)
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError(f'Expansion member checksum failed: {name}')
    with destination.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    info = {'kind':'expanded', 'name':destination.name, 'bytes':destination.stat().st_size,
            'sha256':digest, 'destination':'jaad-expanded-evaluation',
            'release_tag':'evaluation-expansion-2026-11-29', 'language':'English',
            'member_checksums':len(checks), 'verified':True,
            'original_experiment_replaced':False, 'all_frame_is_diagnostic':True}
    (root / 'bundle_info.json').write_text(json.dumps(info, indent=2) + '\n')
    return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    print(json.dumps(package(parser.parse_args().root), indent=2))
