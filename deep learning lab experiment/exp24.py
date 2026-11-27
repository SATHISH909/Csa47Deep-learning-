
from sklearn.linear_model import Perceptron

# Income and credit score
X = [[20000, 500], [30000, 600],
     [50000, 700], [60000, 800],
     [25000, 450], [70000, 850]]

# 1 = Eligible, 0 = Ineligible
y = [0, 0, 1, 1, 0, 1]

# Train perceptron
model = Perceptron(max_iter=1000, random_state=42)
model.fit(X, y)

# Predict loan eligibility
prediction = model.predict([[55000, 750]])

print("Prediction:", prediction[0])

if prediction[0] == 1:
    print("Loan Eligible")
else:
    print("Loan Ineligible")
