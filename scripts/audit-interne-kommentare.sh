#!/usr/bin/env bash
# Audit: Keine internen Hinweise in Kommentaren veröffentlichter Dateien.
# Fängt in HTML-, CSS- und JS-Kommentaren:
#   - Namen aus dem Team (Ludmila) — außer als sichtbarer Text in den drei
#     Rechtsseiten (impressum.html, agb.html, datenschutz.html).
#   - Datumsangaben im Format TT.MM.JJJJ (z. B. 15.11.2026) oder TT.MM. (z. B. 25.11.).
#   - Plan- und Phasennummern ("Launch Plan 7.21").
#   - Export-Nummern ("Export Nr. 152", "Nr. 43", "(Nr. 117)").
#   - Verweise auf interne Dokumente ("WEBSITE.md §X").
#
# Prüft alle veröffentlichten Dateien im Repo (Root, akademie/, assets/,
# tokens/). Nicht geprüft werden Dateien, die in _config.yml exclude stehen,
# sowie scripts/ und docs/.
#
# Rückgabe: 0 wenn keine Treffer, 1 wenn mindestens einer gefunden.

set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

python3 -I - <<'PY'
import os, re, sys

ROOT = os.getcwd()

# Verzeichnisse, die nie geprüft werden (nicht veröffentlicht oder irrelevant).
EXCLUDE_DIRS = {
    '.git', 'scripts', 'docs', 'data', '_site', '.pr-assets',
    'node_modules', 'claude',
}

# Einzelne Dateien, die nicht veröffentlicht werden (vgl. _config.yml exclude).
EXCLUDE_FILES = {
    'styleguide.html',
    'gb-shell.css', 'gb-shell.js',
    'assets/nav-shell.css', 'assets/nav-shell.js',
    'CLAUDE.md', 'README.md',
}

# Rechtsseiten: dort ist „Ludmila Mabn" als sichtbarer Text erlaubt.
LEGAL_FILES = {'impressum.html', 'agb.html', 'datenschutz.html'}

FILE_EXT = {'.html', '.css', '.js', '.md'}

def collect_files():
    for dirpath, dirnames, filenames in os.walk(ROOT):
        rel = os.path.relpath(dirpath, ROOT)
        parts = set(rel.split(os.sep)) if rel != '.' else set()
        if parts & EXCLUDE_DIRS:
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]
        for name in filenames:
            ext = os.path.splitext(name)[1].lower()
            if ext not in FILE_EXT:
                continue
            relpath = os.path.normpath(os.path.join(rel, name)) if rel != '.' else name
            relpath = relpath.replace(os.sep, '/')
            if relpath in EXCLUDE_FILES:
                continue
            yield relpath

# Extrahiert alle Kommentar-Textspannen (HTML, CSS/JS block, JS line) mit
# (zeilen_nr, text). Mehrzeilige Kommentare werden pro Zeile einzeln geführt.
HTML_COMMENT = re.compile(r'<!--(.*?)-->', re.DOTALL)
BLOCK_COMMENT = re.compile(r'/\*(.*?)\*/', re.DOTALL)
LINE_COMMENT = re.compile(r'//([^\n]*)')

STYLE_BLOCK = re.compile(r'<style[^>]*>(.*?)</style>', re.DOTALL | re.IGNORECASE)
SCRIPT_BLOCK = re.compile(r'<script[^>]*>(.*?)</script>', re.DOTALL | re.IGNORECASE)

def comment_spans(text, ext):
    spans = []  # (start, end)
    if ext == '.html':
        for m in HTML_COMMENT.finditer(text):
            spans.append((m.start(1), m.end(1)))
        # eingebettete <style>-Blöcke nach /* */ absuchen
        for sb in STYLE_BLOCK.finditer(text):
            inner = text[sb.start(1):sb.end(1)]
            for m in BLOCK_COMMENT.finditer(inner):
                spans.append((sb.start(1) + m.start(1), sb.start(1) + m.end(1)))
        # eingebettete <script>-Blöcke nach /* */ und // absuchen
        for sb in SCRIPT_BLOCK.finditer(text):
            inner = text[sb.start(1):sb.end(1)]
            for m in BLOCK_COMMENT.finditer(inner):
                spans.append((sb.start(1) + m.start(1), sb.start(1) + m.end(1)))
            for m in LINE_COMMENT.finditer(inner):
                spans.append((sb.start(1) + m.start(1), sb.start(1) + m.end(1)))
    if ext in ('.css', '.js'):
        for m in BLOCK_COMMENT.finditer(text):
            spans.append((m.start(1), m.end(1)))
    if ext == '.js':
        for m in LINE_COMMENT.finditer(text):
            spans.append((m.start(1), m.end(1)))
    return spans

# Muster, die in Kommentaren nicht vorkommen dürfen.
PATTERNS = [
    ('Datum TT.MM.JJJJ', re.compile(r'\b[0-3]?\d\.[01]?\d\.20\d{2}\b')),
    ('Datum TT.MM.',     re.compile(r'(?<!\d)[0-3]?\d\.[01]?\d\.(?!\d)')),
    ('Launch Plan',      re.compile(r'Launch\s*Plan\s*\d', re.IGNORECASE)),
    ('Export Nr.',       re.compile(r'Export\s*Nr\.\s*\d+', re.IGNORECASE)),
    ('Nr. NN',           re.compile(r'\bNr\.\s*\d+', re.IGNORECASE)),
    ('WEBSITE.md §X',    re.compile(r'WEBSITE\.md\s*§', re.IGNORECASE)),
]
NAME_PATTERN = re.compile(r'\bLudmila\b')

def line_at(text, pos):
    return text.count('\n', 0, pos) + 1

hits = []

for rel in collect_files():
    try:
        with open(rel, 'r', encoding='utf-8') as fh:
            text = fh.read()
    except (UnicodeDecodeError, IsADirectoryError):
        continue
    ext = os.path.splitext(rel)[1].lower()
    for start, end in comment_spans(text, ext):
        chunk = text[start:end]
        for label, pat in PATTERNS:
            for m in pat.finditer(chunk):
                abs_pos = start + m.start()
                hits.append((rel, line_at(text, abs_pos), label, m.group(0)))
        # Ludmila nur dann melden, wenn die Datei keine Rechtsseite ist UND
        # der Fund in einem Kommentar steht (darum sind wir hier).
        if rel not in LEGAL_FILES:
            for m in NAME_PATTERN.finditer(chunk):
                abs_pos = start + m.start()
                hits.append((rel, line_at(text, abs_pos), 'Name im Kommentar', m.group(0)))

if hits:
    print('FEHLER: Interne Hinweise in Kommentaren gefunden:', file=sys.stderr)
    for rel, line, label, snippet in sorted(set(hits)):
        print(f'  {rel}:{line}  [{label}]  {snippet}', file=sys.stderr)
    sys.exit(1)

print('OK: Keine internen Hinweise in Kommentaren veröffentlichter Dateien.')
PY
