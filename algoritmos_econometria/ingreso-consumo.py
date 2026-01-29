import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

ingreso = [5, 6, 7, 8, 9, 15, 18, 22, 25, 30]
consumo = [3.2, 3.8, 4.1, 4.5, 5.0, 7.5, 8.9, 11.2, 13.8, 18.5]

df = pd.DataFrame({
    "Ingreso": ingreso,
    "Consumo": consumo
})

Y = df["Consumo"]
X = sm.add_constant(df["Ingreso"])

model = sm.OLS(Y,X).fit()

print(model.summary())

df["Residuos"] = model.resid

plt.figure()
plt.scatter(df["Ingreso"], df["Residuos"])
plt.axhline(0, linestyle="--")
plt.xlabel("Ingreso")
plt.ylabel("Residuos")
plt.title("Residuos vs Ingreso")
plt.show()