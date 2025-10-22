# -*- coding: utf-8 -*-
"""
Hipertansiyon Veri Analizi ve Gorsellestirme
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Matplotlib settings for better visualization
plt.rcParams['font.family'] = ['DejaVu Sans']

# Load data
df = pd.read_csv('hipertansiyon_verisi.csv', encoding='utf-8')

print("Veri Ozeti:")
print(df.describe())
print("\nRisk Dagilimi:")
print(df['hipertansiyon_riski'].value_counts())

# Visualization
plt.figure(figsize=(15, 10))

# 1. Risk categories distribution
plt.subplot(2, 3, 1)
risk_counts = df['hipertansiyon_riski'].value_counts()
plt.pie(risk_counts.values, labels=risk_counts.index, autopct='%1.1f%%', startangle=90)
plt.title('Risk Kategorileri Dagilimi')

# 2. Age vs Systolic Blood Pressure
plt.subplot(2, 3, 2)
colors = {'Dusuk': 'green', 'Orta': 'orange', 'Yuksek': 'red'}
for risk in df['hipertansiyon_riski'].unique():
    subset = df[df['hipertansiyon_riski'] == risk]
    plt.scatter(subset['yas'], subset['sistolik_kan_basinci'], 
               c=colors[risk], label=risk, alpha=0.6)
plt.xlabel('Yas')
plt.ylabel('Sistolik Kan Basinci')
plt.title('Yas vs Sistolik BP (Renk: Risk)')
plt.legend()

# 3. BMI vs Cholesterol
plt.subplot(2, 3, 3)
for risk in df['hipertansiyon_riski'].unique():
    subset = df[df['hipertansiyon_riski'] == risk]
    plt.scatter(subset['vucut_kitle_indeksi'], subset['kolesterol'], 
               c=colors[risk], label=risk, alpha=0.6)
plt.xlabel('Vucut Kitle Indeksi (BMI)')
plt.ylabel('Kolesterol')
plt.title('BMI vs Kolesterol (Renk: Risk)')
plt.legend()

# 4. Systolic BP distribution by risk categories
plt.subplot(2, 3, 4)
df.boxplot(column='sistolik_kan_basinci', by='hipertansiyon_riski', ax=plt.gca())
plt.title('Sistolik BP Dagilimi (Risk Kategorilerine Gore)')
plt.suptitle('')
plt.xlabel('Risk Kategorisi')
plt.ylabel('Sistolik Kan Basinci')

# 5. Age distribution by risk categories
plt.subplot(2, 3, 5)
df.boxplot(column='yas', by='hipertansiyon_riski', ax=plt.gca())
plt.title('Yas Dagilimi (Risk Kategorilerine Gore)')
plt.suptitle('')
plt.xlabel('Risk Kategorisi')
plt.ylabel('Yas')

# 6. BMI distribution by risk categories
plt.subplot(2, 3, 6)
df.boxplot(column='vucut_kitle_indeksi', by='hipertansiyon_riski', ax=plt.gca())
plt.title('BMI Dagilimi (Risk Kategorilerine Gore)')
plt.suptitle('')
plt.xlabel('Risk Kategorisi')
plt.ylabel('Vucut Kitle Indeksi')

plt.tight_layout()
plt.savefig('hipertansiyon_analiz.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nAnaliz tamamlandi. Grafik 'hipertansiyon_analiz.png' olarak kaydedildi.")

# Additional statistics
print("\nEk Istatistikler:")
print("=" * 40)
for risk in df['hipertansiyon_riski'].unique():
    subset = df[df['hipertansiyon_riski'] == risk]
    print(f"\n{risk} Risk Grubu:")
    print(f"  Ortalama Yas: {subset['yas'].mean():.1f}")
    print(f"  Ortalama BMI: {subset['vucut_kitle_indeksi'].mean():.1f}")
    print(f"  Ortalama Sistolik BP: {subset['sistolik_kan_basinci'].mean():.1f}")
    print(f"  Ortalama Diastolik BP: {subset['diastolik_kan_basinci'].mean():.1f}")
    print(f"  Ortalama Kolesterol: {subset['kolesterol'].mean():.1f}")
    print(f"  Sigara Icen Orani: {(subset['sigara_icme'] == 'Evet').mean()*100:.1f}%")
    print(f"  Aile Hipertansiyon Gecmisi: {(subset['aile_hipertansiyon'] == 'Evet').mean()*100:.1f}%")
