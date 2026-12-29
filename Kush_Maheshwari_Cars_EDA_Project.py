# Exploratory Data Analysis on a Cars Dataset
# Student: Kush Maheshwari
# Beginner-friendly project. The sample dataset is generated in this file
# so the program can run without downloading an external CSV file.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# 1. Create a sample cars dataset
np.random.seed(10)
number_of_cars = 120

brands = ["Maruti", "Hyundai", "Tata", "Honda", "Toyota", "BMW"]
fuel_types = ["Petrol", "Diesel", "CNG", "Electric"]
transmissions = ["Manual", "Automatic"]

brand = np.random.choice(brands, number_of_cars,
                         p=[0.25, 0.22, 0.20, 0.13, 0.12, 0.08])
year = np.random.randint(2012, 2026, number_of_cars)
fuel = np.random.choice(fuel_types, number_of_cars,
                        p=[0.48, 0.30, 0.15, 0.07])
transmission = np.random.choice(transmissions, number_of_cars,
                                p=[0.65, 0.35])
mileage = np.random.normal(18, 4, number_of_cars).clip(5, 32).round(1)
engine = np.random.choice([800, 1000, 1200, 1500, 1800, 2000, 2500],
                          number_of_cars)
horsepower = (engine * 0.075 + np.random.normal(35, 12, number_of_cars)).clip(40, 250).round(0)

brand_price = {"Maruti": 550000, "Hyundai": 750000, "Tata": 700000,
               "Honda": 900000, "Toyota": 1300000, "BMW": 4200000}
price = []
for i in range(number_of_cars):
    age = 2026 - year[i]
    value = brand_price[brand[i]] - age * 35000 + engine[i] * 180
    if transmission[i] == "Automatic":
        value += 90000
    if fuel[i] == "Electric":
        value += 250000
    value += np.random.normal(0, 90000)
    price.append(max(180000, round(value, -3)))

cars = pd.DataFrame({
    "Brand": brand,
    "Year": year,
    "Price_INR": price,
    "Fuel_Type": fuel,
    "Mileage_kmpl": mileage,
    "Engine_CC": engine,
    "Transmission": transmission,
    "Horsepower": horsepower
})

# Add a few data-quality issues to demonstrate cleaning.
cars.loc[2, "Mileage_kmpl"] = np.nan
cars.loc[5, "Fuel_Type"] = " petrol "
cars = pd.concat([cars, cars.iloc[[0]]], ignore_index=True)

# 2. Understand the dataset
print("\\nDATASET OVERVIEW")
print("Shape before cleaning:", cars.shape)
print("\\nFirst five rows:")
print(cars.head())
print("\\nData types:")
print(cars.dtypes)
print("\\nMissing values:")
print(cars.isnull().sum())
print("\\nDuplicate rows:", cars.duplicated().sum())

# 3. Clean the dataset
cars["Fuel_Type"] = cars["Fuel_Type"].str.strip().str.title()
cars["Mileage_kmpl"] = cars["Mileage_kmpl"].fillna(cars["Mileage_kmpl"].median())
cars = cars.drop_duplicates().reset_index(drop=True)

print("\\nShape after cleaning:", cars.shape)
print("\\nMissing values after cleaning:")
print(cars.isnull().sum())

# 4. Descriptive statistics
print("\\nNUMERICAL SUMMARY")
print(cars.describe())
print("\\nCATEGORICAL SUMMARY")
print(cars.describe(include="object"))

# 5. Visual analysis
os.makedirs("kush_eda_charts", exist_ok=True)

plt.figure(figsize=(7, 4))
plt.hist(cars["Price_INR"], bins=12, edgecolor="black")
plt.title("Distribution of Car Prices")
plt.xlabel("Price (INR)")
plt.ylabel("Number of Cars")
plt.tight_layout()
plt.savefig("kush_eda_charts/01_price_histogram.png")
plt.show()

plt.figure(figsize=(7, 4))
cars["Brand"].value_counts().plot(kind="bar", edgecolor="black")
plt.title("Number of Cars by Brand")
plt.xlabel("Brand")
plt.ylabel("Number of Cars")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("kush_eda_charts/02_brand_count.png")
plt.show()

plt.figure(figsize=(7, 4))
cars.boxplot(column="Price_INR", by="Fuel_Type")
plt.title("Car Price by Fuel Type")
plt.suptitle("")
plt.xlabel("Fuel Type")
plt.ylabel("Price (INR)")
plt.tight_layout()
plt.savefig("kush_eda_charts/03_price_fuel_boxplot.png")
plt.show()

plt.figure(figsize=(7, 4))
plt.scatter(cars["Year"], cars["Price_INR"], alpha=0.7)
plt.title("Relationship Between Year and Car Price")
plt.xlabel("Manufacturing Year")
plt.ylabel("Price (INR)")
plt.tight_layout()
plt.savefig("kush_eda_charts/04_year_price_scatter.png")
plt.show()

plt.figure(figsize=(7, 4))
plt.scatter(cars["Mileage_kmpl"], cars["Price_INR"], alpha=0.7)
plt.title("Mileage vs Car Price")
plt.xlabel("Mileage (km/l)")
plt.ylabel("Price (INR)")
plt.tight_layout()
plt.savefig("kush_eda_charts/05_mileage_price_scatter.png")
plt.show()

numeric_data = cars.select_dtypes(include="number")
plt.figure(figsize=(7, 5))
plt.imshow(numeric_data.corr(), cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="Correlation")
plt.xticks(range(len(numeric_data.columns)), numeric_data.columns, rotation=45, ha="right")
plt.yticks(range(len(numeric_data.columns)), numeric_data.columns)
plt.title("Correlation Heatmap")
for row in range(len(numeric_data.columns)):
    for col in range(len(numeric_data.columns)):
        plt.text(col, row, f"{numeric_data.corr().iloc[row, col]:.2f}",
                 ha="center", va="center", fontsize=7)
plt.tight_layout()
plt.savefig("kush_eda_charts/06_correlation_heatmap.png")
plt.show()

# 6. Simple findings from this sample
print("\\nKEY FINDINGS")
print("Most common brand:", cars["Brand"].mode()[0])
print("Most common fuel type:", cars["Fuel_Type"].mode()[0])
print("Average car price (INR):", round(cars["Price_INR"].mean(), 2))
print("Average mileage (km/l):", round(cars["Mileage_kmpl"].mean(), 2))
print("Average price by transmission:")
print(cars.groupby("Transmission")["Price_INR"].mean())

print("\\nAnalysis completed successfully.")
