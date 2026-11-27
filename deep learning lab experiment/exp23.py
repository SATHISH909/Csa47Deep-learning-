
import numpy as np

q = np.zeros((3, 2))
alpha = 0.1
gamma = 0.9

for episode in range(100):
    state = np.random.randint(0, 3)
    action = np.argmax(q[state])

    reward = 10 if action == state % 2 else -5
    next_state = np.random.randint(0, 3)

    q[state, action] += alpha * (
        reward + gamma * np.max(q[next_state]) - q[state, action]
    )

print("Q-Table:")
print(q)
print("Optimal Actions:", np.argmax(q, axis=1))
