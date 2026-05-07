import re

with open('/home/user/rl-proj/rl-proj/presentation_8min.md', 'r', encoding='utf-8') as f:
    text = f.read()

text = text.replace('| Random Dispatch | 27203.6 | 0.352 | 0.553 |', '| Random Dispatch | 26443.6 | 0.352 | 0.553 |')
text = text.replace('| Stay | 25828.8 | 0.282 | 0.640 |', '| Stay | 25068.8 | 0.282 | 0.640 |')
text = text.replace('| Greedy Demand | 19242.1 | 0.222 | 0.717 |', '| Greedy Demand | 18482.1 | 0.222 | 0.717 |')
text = text.replace('| SARSA n=1 | 32778.1 | 0.398 | 0.492 |', '| SARSA n=1 | 29487.8 | 0.381 | 0.516 |')
text = text.replace('| Q-learning | 28154.7 | 0.357 | 0.546 |', '| Q-learning | 25730.7 | 0.333 | 0.578 |')

text = text.replace('32778', '29488')
text = text.replace('5575', '3044')
text = text.replace('4623', '3757')
text = text.replace('0.398', '0.381')
text = text.replace('0.492', '0.516')

with open('/home/user/rl-proj/rl-proj/presentation_8min.md', 'w', encoding='utf-8') as f:
    f.write(text)

