"""Fetch a deterministic subset of Google's Groove MIDI Dataset (CC BY 4.0)."""
import argparse
import csv
import hashlib
from pathlib import Path

URL = 'https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0.zip'
INFO = '3e17eef2f18012c0160c183ad5b106964eb429876cceb1eee1b746def4e6b11b'
TRAIN = ('drummer4/session1/3', 'drummer4/session1/4', 'drummer6/session1/1',
         'drummer6/session1/3', 'drummer10/session1/6', 'drummer10/session1/7')
TEST = ('drummer1/eval_session/1', 'drummer3/session1/11', 'drummer5/eval_session/7',
        'drummer7/eval_session/1', 'drummer8/eval_session/7', 'drummer9/session1/7')


EXTRA_TRAIN = ('drummer6/session3/2', 'drummer4/session1/1', 'drummer10/session1/4', 'drummer10/session1/8')
EXTRA_TEST = ('drummer1/eval_session/2', 'drummer3/session1/14', 'drummer5/eval_session/2',
              'drummer7/session3/109', 'drummer8/eval_session/2')


def selection(root, extra=False):
    info = root / 'info.csv'
    if hashlib.sha256(info.read_bytes()).hexdigest() != INFO:
        raise ValueError('Unexpected metadata')
    with info.open(encoding='utf8') as f:
        rows = {r['id']: r for r in csv.DictReader(f)}
    train = TRAIN + EXTRA_TRAIN if extra else TRAIN
    test = TEST + EXTRA_TEST if extra else TEST
    result = [rows[key] for key in train + test]
    for row in result:
        if row['split'] != ('train' if row['id'] in train else 'test'):
            raise ValueError(row['id'])
    return result


def verify(root, extra=False):
    rows = selection(root, extra)
    manifest = Path(__file__).with_name('data') / 'groove_sources.csv'
    with manifest.open(encoding='utf-8-sig') as f:
        expected = {r['id']: r for r in csv.DictReader(f)}
    if extra:
        with manifest.with_name('hat_sources.csv').open(encoding='utf-8-sig') as f:
            expected.update({r['id']: r for r in csv.DictReader(f)})
    for row in rows:
        for field in ('audio_filename', 'midi_filename'):
            if hashlib.sha256((root/row[field]).read_bytes()).hexdigest() != expected[row['id']][field+'_sha256']:
                raise ValueError('File differs from study: ' + row[field])
    return rows


def fetch(root, extra=False):
    import remotezip
    import requests
    from requests.adapters import HTTPAdapter
    root.mkdir(exist_ok=True, parents=True)
    with requests.Session() as session:
        session.mount('https://', HTTPAdapter(max_retries=3))
        with remotezip.RemoteZip(URL, initial_buffer_size=524288, session=session, timeout=60) as z:
            def save(name):
                import zlib
                dest = root / name
                member = 'groove/' + name
                if dest.exists() and zlib.crc32(dest.read_bytes()) == z.getinfo(member).CRC:
                    return
                blob = z.read(member)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(blob)
                print(name, len(blob), flush=True)
            save('info.csv')
            for row in selection(root, extra):
                for field in ('midi_filename', 'audio_filename'):
                    save(row[field])
    verify(root, extra)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--extra', action='store_true')
    args = parser.parse_args()
    fetch(args.root, args.extra)

