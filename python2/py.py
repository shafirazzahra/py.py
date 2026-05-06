import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('data_praktikum.csv')
print(df.head())

df.info()

df.isnull().sum()

df = df[df['Price_Per_Unit'] > 0]

df['Order_Date'] = pd.to_datetime(df['Order_Date'])

df['Month'] = df['Order_Date'].dt.to_period('M').astype(str)
monthly_sales = df.groupby('Month')['Total_Sales'].sum()
plt.figure(figsize=(10,5))

plt.plot(monthly_sales.index, monthly_sales.values, marker='o', color='b')
plt.title('Tren Penjualan Bulanan')
plt.xticks(rotation=45)
plt.show()

correlation = df[['Total_Sales', 'Ad_Budget', 'Price_Per_Unit']].corr()
sns.heatmap(correlation, annot=True, cmap='coolwarm')
plt.title('Peta Korelasi Antar Variabel')
plt.show()

#identifikasi produk
import matplotlib.pyplot as plt

plt.scatter(df['Price_Per_Unit'], df['Quantity'])
plt.xlabel('Price Per Unit')
plt.ylabel('Quantity')
plt.title('Underperforming Products')
plt.show()

#segmentasi pelanggan
import pandas as pd
import datetime as dt


df['Order_Date'] = pd.to_datetime(df['Order_Date'])


snapshot_date = df['Order_Date'].max() + dt.timedelta(days=1)


rfm = df.groupby('CustomerID').agg({
    'Order_Date': lambda x: (snapshot_date - x.max()).days, 
    'Order_ID': 'count',                                     
    'Total_Sales': 'sum'                                     
})


rfm.columns = ['Recency', 'Frequency', 'Monetary']

print(rfm.head())


rfm['R_Score'] = pd.qcut(rfm['Recency'], 5, labels=[5,4,3,2,1])


rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 5, labels=[1,2,3,4,5])


rfm['M_Score'] = pd.qcut(rfm['Monetary'], 5, labels=[1,2,3,4,5])

rfm['RFM_Group'] = (
    rfm['R_Score'].astype(str) + 
    rfm['F_Score'].astype(str) + 
    rfm['M_Score'].astype(str)
)

print(rfm.head())

def segment_customer(row):
    if row['RFM_Group'] == '555':
        return 'Best Customer'
    elif row['R_Score'] >= 4 and row['F_Score'] >= 4:
        return 'Loyal Customer'
    elif row['M_Score'] == 5:
        return 'Big Spender'
    elif row['R_Score'] <= 2:
        return 'At Risk'
    else:
        return 'Regular Customer'

rfm['Segment'] = rfm.apply(segment_customer, axis=1)

print(rfm.head())

import matplotlib.pyplot as plt

rfm['Segment'].value_counts().plot(kind='bar')
plt.title('Distribusi Segmentasi Pelanggan')
plt.xlabel('Segment')
plt.ylabel('Jumlah Pelanggan')
plt.show()

#analisis kontribusi produk
category_eff = df.groupby('Product_Category').agg({
    'Total_Sales':'sum',
    'Ad_Budget':'sum'
})

category_eff['Efficiency'] = category_eff['Total_Sales'] / category_eff['Ad_Budget']
category_eff.sort_values('Efficiency').plot(kind='barh')
plt.title('Efisiensi Kategori Produk')
plt.show()

#Analisis kontribusi kategori
import pandas as pd
import datetime as dt


df['Order_Date'] = pd.to_datetime(df['Order_Date'])


snapshot_date = df['Order_Date'].max() + dt.timedelta(days=1)


rfm = df.groupby('CustomerID').agg({
    'Order_Date': lambda x: (snapshot_date - x.max()).days,
    'Order_ID': 'count',
    'Total_Sales': 'sum'
})

rfm.columns = ['Recency', 'Frequency', 'Monetary']

rfm['R_Score'] = pd.qcut(rfm['Recency'], 5, labels=[5,4,3,2,1])
rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 5, labels=[1,2,3,4,5])
rfm['M_Score'] = pd.qcut(rfm['Monetary'], 5, labels=[1,2,3,4,5])


rfm[['R_Score','F_Score','M_Score']] = rfm[['R_Score','F_Score','M_Score']].astype(int)


rfm['RFM_Group'] = (
    rfm['R_Score'].astype(str) +
    rfm['F_Score'].astype(str) +
    rfm['M_Score'].astype(str)
)

print(rfm.head())

import seaborn as sns
import matplotlib.pyplot as plt

pivot = rfm.pivot_table(
    index='R_Score',
    columns='F_Score',
    values='Monetary',
    aggfunc='mean'
)

sns.heatmap(pivot, annot=True, cmap='coolwarm')

plt.title('Heatmap RFM (Monetary)')
plt.show()

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression


X = df[['Ad_Budget']]
y = df['Total_Sales']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)


print("Koefisien Iklan:", model.coef_[0])
print("R2 Score:", model.score(X_test, y_test))


plt.scatter(X, y, color='blue')
plt.plot(X, model.predict(X), color='red')

plt.xlabel('Ad Budget')
plt.ylabel('Total Sales')
plt.title('Regresi Linear: Ad Budget vs Sales')
plt.show()

# 1. Business Question

# Tujuan analisis ini adalah untuk mengetahui:
# Produk mana yang mahal tapi jarang laku
# Siapa pelanggan terbaik
# Kategori mana yang paling efektif dalam iklan
# Apakah iklan berpengaruh ke penjualan

# 2. Data Wrangling

# Yang dilakukan pada data:
# Hapus data duplikat
# Atasi data kosong
# Ubah Order_Date jadi datetime
# Tambah kolom Total_Sales = Quantity × Price_Per_Unit

# 3. Insights
# Produk mahal cenderung penjualannya sedikit
# Pelanggan terbagi jadi beberapa kategori (Best, Loyal, At Risk)
# Ada kategori yang boros iklan tapi hasilnya kecil
# Iklan punya pengaruh ke penjualan, tapi tidak semuanya besar

# 4. Recommendation
# Turunkan harga atau kasih promo untuk produk yang tidak laku
# Kasih reward ke pelanggan terbaik
# Kasih promo ke pelanggan yang sudah lama tidak beli
# Kurangi iklan yang tidak efektif
# Fokus ke strategi iklan yang menghasilkan penjualan