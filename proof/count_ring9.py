"""Counts the ten outputs of check.py for cert_ring9: every part once, 1540 label choices, 10780 matrices, one checker, one file of coefficients."""
import re, sys
t = open(sys.argv[1]).read()
parts = sorted(int(k) for k in re.findall(r'part (\d+) of 10 passed', t))
rows = [(int(a), int(b)) for a, b in re.findall(r'K_e: (\d+) of 1540 label patterns, (\d+) matrices positive', t)]
one = lambda word: len(set(re.findall(word + r' ([0-9a-f]{64})', t))) == 1
ok = parts == list(range(1, 11)) and sum(a for a, b in rows) == 1540 and sum(b for a, b in rows) == 10780 and one('check.py') and one('coefficients')
print('PROVED: E >= -0.4472 N   (all ten parts, 1540 label choices, 10780 matrices)' if ok else 'INCOMPLETE')
sys.exit(not ok)
