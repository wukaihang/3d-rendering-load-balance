"""Verify the official GOCAD archive before streaming named members to local files."""
import argparse
import hashlib
from pathlib import Path
import shutil
import urllib.request
import zipfile

SOURCES = {
    'R1': ('https://www.ring-team.org/ring_dl/public/collon/3D_Surface_Model_MerlebachMine_Collon_etal_2014.zip',
           'f71be2c03ec28a1298d4846c04663a02cafe4ec963a46b1e89e511dc0baa95b3',
           {'M': '3D_Surface_Model_MerlebachMine_CollonDrouaillet_etal_2014.ts'}),
    'R2': ('https://cms.geo.admin.ch/ogd/geology/jura3d/swissJURA3D_MA1_Horizon_and_Faults_GOCAD_20260318.zip',
           '44b166970dbbf4b49a40f58552a9a3538b1d3c0d7a7aff53bfa6a212e8ad8fb5',
           {'H': 'swissJURA3D_MA1_Horizon_20260317.ts', 'F': 'swissJURA3D_MA1_Faults_20260317.ts'})
}

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda: f.read(1 << 20), b''):
            h.update(buf)
    return h.hexdigest()

def prepare(key, supplied, folder):
    url, expected, members = SOURCES[key]
    base = folder / key
    base.mkdir(exist_ok=True, parents=True)
    archive = supplied or base / 'source.zip'
    if supplied is None and not archive.exists():
        tmp = base / 'source.zip.part'
        with urllib.request.urlopen(url, timeout=100) as src, tmp.open('wb') as out:
            shutil.copyfileobj(src, out)
        if digest(tmp) != expected:
            raise ValueError(f'Archive changed. Inspect {url} and group mapping before updating hashes.')
        tmp.replace(archive)
    if digest(archive) != expected:
        raise ValueError(f'Unexpected SHA-256 for {archive}. Check the official archive version.')
    with zipfile.ZipFile(archive) as z:
        for prefix, member in members.items():
            tmp = base / (prefix+'.part')
            with z.open(member) as f, tmp.open('wb') as out:
                shutil.copyfileobj(f, out)
            tmp.replace(base / (prefix+'.ts'))
    print(key, expected, base)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=SOURCES)
    p.add_argument('--zip', type=Path, help='Use a previously downloaded official ZIP')
    p.add_argument('--data', type=Path, default=Path('data'))
    args = p.parse_args()
    prepare(args.dataset, args.zip, args.data)
