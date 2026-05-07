with open('/home/user/rl-proj/rl-proj/README.md', 'r', encoding='utf-8') as f:
    text = f.read()

old_env = "- Time periods: morning peak, lunch, evening peak, dinner."
new_env = "- Time periods: morning peak, lunch, evening peak, dinner.\n- Episode steps: 96 steps per day (episode), representing 15-minute intervals (1440 min / 96 = 15 min)."

text = text.replace(old_env, new_env)

with open('/home/user/rl-proj/rl-proj/README.md', 'w', encoding='utf-8') as f:
    f.write(text)

