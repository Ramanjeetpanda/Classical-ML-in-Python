import matplotlib.pyplot as plt
import pandas as pd
import random

df = pd.read_csv("data.csv")


def CostFunction(w, b, data):
    total_error = 0
    
    for i in range(len(data)):
        x = data.iloc[i].study_hours
        y = data.iloc[i].exam_score
        total_error += (y - (w * x + b)) ** 2
    return total_error / len(data)


def gradient(w_now, b_now, data, rate):
    w_gradient = 0
    b_gradient = 0
    n = len(data)

    for i in range(n):
        x = data.iloc[i].study_hours
        y = data.iloc[i].exam_score

      
        w_gradient +=  x * (y - (w_now * x + b_now))
        b_gradient +=  (y - (w_now * x + b_now))

    
    w_gradient  = (w_gradient * -2)/n  
    b_gradient  = (b_gradient * -2)/n

    w_new = w_now - (rate * w_gradient)
    b_new = b_now - (rate * b_gradient)

    return w_new, b_new

    


epoch = 1000
w = random.randint(1,8)
b = random.randint(1,8)
learning_rate = 0.01
print(f"Inital Cost (MSE): {CostFunction(w, b, df):.4f}")

for i in range(epoch):
    w, b = gradient(w, b, df, learning_rate)

print(f"Final w: {w:.4f}, Final b: {b:.4f}")
print(f"Final Cost (MSE): {CostFunction(w, b, df):.4f}")

# Plot the data and the best-fit line
plt.scatter(df.study_hours, df.exam_score, label="Data")
plt.plot(
    df.study_hours,
    w * df.study_hours + b,
    color="red",
    label="Regression Line",
)
plt.xlabel("Study Hours")
plt.ylabel("Exam Score")
plt.legend()
plt.show()
