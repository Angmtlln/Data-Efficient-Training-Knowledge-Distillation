"""Check the legacy report, its source list, and its method cards."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_SECTIONS = (
    '## Идея и реализация',
    '## Метрики и сравнение',
    '## Сравнение со статьями',
    '## Вывод',
    '## Каждый запуск',
)
TEMPLATE_TOKEN = re.compile(r'\{\{[A-Z_]+\}\}')
FIRST_PERSON = re.compile(r'\b(?:[Мм]ы|нас|нам|[Нн]аш(?:а|е|и|его|ей|ем|их|им|ими|у)?)\b')
MARKDOWN_TARGET = re.compile(r'\]\(([^)]+)\)')


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_catalog(methods, families, sources, cards):
    if len(cards) != 28 or len(methods) != 28:
        raise ValueError(f'Expected 28 method cards and entries; found {len(cards)} cards and {len(methods)} entries')
    for name, method in methods.items():
        if method['family'] not in families:
            raise ValueError(f'Unknown family for method {name}: {method["family"]}')
    for name, family in families.items():
        missing = [key for key in family['sources'] if key not in sources]
        if missing:
            raise ValueError(f'Unknown sources for family {name}: {missing}')


def check_document(path):
    text = path.read_text(encoding='utf-8')
    is_card = path.parent == ROOT / 'results/methods'
    is_template = path.name == 'report_template.md'
    if is_card:
        missing = [section for section in REQUIRED_SECTIONS if section not in text]
        if missing:
            raise ValueError(f'{path}: missing required sections: {missing}')
    if 'ё' in text or 'Ё' in text:
        raise ValueError(f'{path}: unsupported spelling')
    if not is_template and TEMPLATE_TOKEN.search(text):
        raise ValueError(f'{path}: unresolved template token')
    if (path == ROOT / 'REPORT.md' or path.parent in (ROOT / 'docs', ROOT / 'results/methods')) and FIRST_PERSON.search(text):
        raise ValueError(f'{path}: first-person wording')
    for target in MARKDOWN_TARGET.findall(text):
        if target.startswith(('https:', 'http:', '#')):
            continue
        base = ROOT if is_template else path.parent
        if not (base / target.split('#')[0]).exists():
            raise ValueError(f'{path}: broken local link: {target}')


def main():
    methods = load_json(ROOT / 'docs/methods.json')
    sources = load_json(ROOT / 'docs/sources.json')
    families = load_json(ROOT / 'docs/families.json')
    cards = sorted((ROOT / 'results/methods').glob('*.md'))
    check_catalog(methods, families, sources, cards)
    for path in [ROOT / 'REPORT.md', ROOT / 'docs/report_template.md', ROOT / 'docs/SOURCES.md', *cards]:
        check_document(path)
    print('28 method cards, source mapping, spelling and local links: OK')


if __name__ == '__main__':
    main()
