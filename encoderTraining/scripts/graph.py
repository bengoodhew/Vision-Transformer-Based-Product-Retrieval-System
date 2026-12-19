from matplotlib import pyplot as plt
import pandas as pd
import numpy as np


df = pd.read_json("metrics.json")
print(df.head())

inDomainY = df["inDomain-top1k"]
crossDomainY = df["phone-top1k"]
x = np.linspace(0, len(df) - 1, len(df))
plt.plot(x, inDomainY)
plt.plot(x, crossDomainY)
plt.show()