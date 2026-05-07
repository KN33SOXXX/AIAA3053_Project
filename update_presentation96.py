with open('/home/user/rl-proj/rl-proj/presentation_8min.md', 'r', encoding='utf-8') as f:
    text = f.read()

text = text.replace('- 默认 20 辆出租车，96 个 step', '- 默认 20 辆出租车，每天 96 个 step（按现实中 15 分钟/step 切分）')
text = text.replace('每个 episode 表示一天，一天包含 96 个调度 step。', '每个 episode 表示一天。一天被划分为 96 个调度 step，相当于现实中的每 15 分钟执行一次调度决策，以捕捉需求潮汐变化。')

with open('/home/user/rl-proj/rl-proj/presentation_8min.md', 'w', encoding='utf-8') as f:
    f.write(text)

