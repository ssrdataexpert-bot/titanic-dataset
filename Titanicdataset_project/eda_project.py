import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#1 step1:cleaning the data

df=pd.read_csv("titanic.csv")
print(df.describe())
print(df.info())
print(df.head())

#handling missing values and duplicates

df.drop_duplicates()
df["Age"]=df["Age"].fillna(df["Age"].mean())

#filtering class 
firstclass=df[df["Pclass"] == 1]
print("passengers with 1st class:\n",firstclass.head())


survival_by_class=df.groupby("Pclass")["Survived"].mean()

plt.bar(survival_by_class.index, survival_by_class.values)
plt.xlabel=("Pclass")
plt.title("survival of people based on class ")
plt.show()

#age distribution using histogram

# Age distribution using histogram
sns.histplot(df["Age"], bins=20, kde=True, color="green")
plt.title("Age Distribution of Titanic Passengers")
plt.show()

#scatterplot : age vs fare

plt.scatter(df["Age"],df["Fare"])
plt.show()
df.info()