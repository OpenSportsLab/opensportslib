#!/usr/bin/env python3
"""Validate portable release evidence and generated documentation offline."""
import argparse
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import shutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.reproduction.public_evidence import assert_public
from tools.reproduction.release_catalog import CATALOG, load_catalog, render_docs


def validate(root=ROOT):
    root = Path(root)
    document = load_catalog(root / CATALOG)
    identities = set()
    for record in document['runs']:
        identity = record['key'], record['huggingface']['commit']
        if identity in identities:
            raise ValueError('Duplicate immutable release')
        identities.add(identity)
        if record['status'] != 'completed':
            raise ValueError('Public release includes unfinished training')
        for name in ('model_url', 'config_url'):
            url = record['huggingface'][name]
            if '/resolve/' + record['huggingface']['commit'] + '/' not in url:
                raise ValueError('Release artifact does not pin its immutable model commit')
        prediction = record['huggingface'].get('predictions', {})
        if prediction:
            if not prediction.get('sha256') or not re.search(r'/resolve/[0-9a-f]{40}/', prediction.get('url', '')):
                raise ValueError('Prediction identity is incomplete')
        for relative in record.get('evidence', {}).values():
            path = (root / relative).resolve()
            if not path.is_relative_to(root.resolve()) or not path.is_file():
                raise ValueError('Release evidence is missing or outside the checkout')
            assert_public(json.loads(path.read_text()))
    for path in (root / 'reproduction/releases').rglob('*.json'):
        assert_public(json.loads(path.read_text()))
    for path in (root / 'docs').rglob('*.md'):
        text = path.read_text()
        if re.search(r'<(?:details|summary)(?:\s|>)', text):
            raise ValueError(f'Collapsed documentation table in {path.relative_to(root)}')
        if re.search(r'/(?:home|ibex/(?:scratch|user))/[^/\s]+/|conf-[\w.-]+', text):
            raise ValueError(f'Machine-specific example in {path.relative_to(root)}')
        if re.search(r'\b(?:job|array|reporter|dispatcher)[ _-]*(?:id)?\s*[`:=#]*\s*\d{7,}\b', text, re.I):
            raise ValueError(f'Live scheduler record in {path.relative_to(root)}')
    # Regeneration must be stable; future updates cannot silently drop manual text.
    with TemporaryDirectory(prefix='osl-publication-') as temporary:
        stage = Path(temporary)
        shutil.copytree(root / 'docs', stage / 'docs')
        (stage / 'reproduction').mkdir()
        shutil.copyfile(root / 'reproduction/dataset-cards.yaml', stage / 'reproduction/dataset-cards.yaml')
        render_docs(document, stage)
        for path in (stage / 'docs').rglob('*.md'):
            if path.read_bytes() != (root / path.relative_to(stage)).read_bytes():
                raise ValueError(f'Stale generated release documentation: {path.relative_to(stage)}')
    return {'released_experiments': len(identities), 'historical_runs': len(document.get('historical_runs', [])),
            'models': len(document.get('models', [])), 'status': 'passed',
            'scope': 'Offline metadata/privacy/render checks; remote artifacts and numerical training are not re-run.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(validate(args.root), indent=2))


if __name__ == '__main__':
    main()
