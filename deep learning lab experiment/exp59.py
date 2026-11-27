
import numpy as np
import matplotlib.pyplot as plt

gradient = 1.0
values = []

for step in range(1, 21):
    gradient *= 0.5
    values.append(gradient)
    print("Time Step:", step, "Gradient:", gradient)

plt.plot(range(1, 21), values, marker='o')
plt.xlabel("Time Steps")
plt.ylabel("Gradient Value")
plt.title("Vanishing Gradient in RNN")
plt.grid()
plt.show()
