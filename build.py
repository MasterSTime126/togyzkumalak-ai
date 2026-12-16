"""Puts the rules, the AI and the trained networks into one file: togyzkumalak.html"""
import json, os
R = os.path.dirname(os.path.abspath(__file__))
read = lambda p: open(os.path.join(R, p), encoding='utf-8').read()
page = read('src/game.html')
for mark, text in {'/*ENGINE*/': read('src/engine.js'), '/*AI*/': read('src/ai.js'), '/*NET*/null': read('weights/value.json'),
                   '/*OLD*/null': read('weights/old_2025.json'), '/*RES*/null': read('weights/results.json')}.items():
    assert page.count(mark) == 1, mark
    page = page.replace(mark, text)
open(os.path.join(R, 'togyzkumalak.html'), 'w', encoding='utf-8').write(page)
print('togyzkumalak.html', len(page) // 1024, 'KB')
