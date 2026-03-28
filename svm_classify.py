#!/usr/bin/env python3
"""Support Vector Machine (linear) from scratch via SGD."""
import sys, json, random, math

class LinearSVM:
    def __init__(self, lr=0.001, C=1.0, epochs=1000):
        self.lr, self.C, self.epochs = lr, C, epochs
    def fit(self, X, y):
        n, d = len(X), len(X[0])
        self.w = [0.0]*d; self.b = 0.0
        for _ in range(self.epochs):
            for i in range(n):
                margin = y[i] * (sum(self.w[j]*X[i][j] for j in range(d)) + self.b)
                if margin >= 1:
                    for j in range(d): self.w[j] -= self.lr * self.w[j]
                else:
                    for j in range(d): self.w[j] -= self.lr * (self.w[j] - self.C * y[i] * X[i][j])
                    self.b += self.lr * self.C * y[i]
    def predict(self, X):
        return [1 if sum(self.w[j]*x[j] for j in range(len(x))) + self.b >= 0 else -1 for x in X]

def main():
    if "--demo" in sys.argv:
        random.seed(42)
        X = [[random.gauss(2,1), random.gauss(2,1)] for _ in range(20)] + \
            [[random.gauss(-2,1), random.gauss(-2,1)] for _ in range(20)]
        y = [1]*20 + [-1]*20
        svm = LinearSVM(); svm.fit(X, y)
        preds = svm.predict(X)
        acc = sum(1 for p,t in zip(preds,y) if p==t)/len(y)
        print(f"SVM trained on 40 points, accuracy: {acc:.1%}")
        print(f"Weights: {[round(w,4) for w in svm.w]}, bias: {round(svm.b,4)}")
    else:
        data = json.loads(sys.stdin.read())
        svm = LinearSVM(); svm.fit(data["X"], data["y"])
        preds = svm.predict(data.get("test", data["X"]))
        print(json.dumps(preds))

if __name__ == "__main__":
    main()
