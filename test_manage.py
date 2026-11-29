"""Check safe recovery of the JSON-manifest PIE archive and legacy checksum files."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import manage


class ArchiveRecoveryTests(unittest.TestCase):
    def manifest(self, content=b'archived model scores'):
        return {'files': {'scores.txt': {'bytes': len(content),
                'sha256': hashlib.sha256(content).hexdigest()}}}

    def test_json_restore_is_verified_and_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);archive=root/'result.zip'
            with zipfile.ZipFile(archive,'w') as z:
                z.writestr('scores.txt',b'archived model scores')
                z.writestr('MANIFEST.json',json.dumps(self.manifest()))
            item={'sha256':manage.sha256(archive),'bytes':archive.stat().st_size,
                  'destination':'pie-fusion','manifest':'MANIFEST.json'}
            with patch.object(manage,'ARTIFACTS',root/'artifacts'),patch.object(manage,'assets',return_value=[item]):
                manage.restore(archive)
                manage.restore(archive)
            output=root/'artifacts/pie-fusion'
            self.assertEqual(manage.verify_members(output),1)
            (output/'scores.txt').write_bytes(b'changed! model scores')
            with self.assertRaisesRegex(ValueError,'checksum failed'):
                manage.verify_members(output)

    def test_json_manifest_cannot_read_outside_restore_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'restored';folder.mkdir()
            (root/'outside.txt').write_bytes(b'outside')
            entry={'bytes':7,'sha256':hashlib.sha256(b'outside').hexdigest()}
            (folder/'MANIFEST.json').write_text(json.dumps({'files':{'../outside.txt':entry}}))
            with self.assertRaisesRegex(ValueError,'Unsafe archive path'):
                manage.verify_members(folder)

    def test_legacy_checksum_format_still_verifies(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'legacy.txt').write_bytes(b'unchanged')
            (root/'SHA256SUMS.txt').write_text(hashlib.sha256(b'unchanged').hexdigest()+'  legacy.txt\n')
            self.assertEqual(manage.verify_members(root),1)


if __name__=='__main__':unittest.main()
