# -*- coding: utf-8 -*-
"""
Hipertansiyon Risk Prediction - Clinical Indicators
Feature engineering and Decision Tree for hypertension risk prediction
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Matplotlib settings for better visualization
plt.rcParams['font.family'] = ['DejaVu Sans']

class HipertansiyonTahmini:
    def __init__(self):
        self.model = None
        self.label_encoders = {}
        self.feature_importance = None
        
    def generate_synthetic_data(self, n_samples=1000):
        """
        Generate synthetic hypertension data based on clinical indicators
        """
        np.random.seed(42)
        
        # Basic demographic features
        data = {
            'yas': np.random.normal(55, 15, n_samples),
            'cinsiyet': np.random.choice(['Erkek', 'Kadin'], n_samples, p=[0.5, 0.5]),
            'vucut_kitle_indeksi': np.random.normal(27, 5, n_samples),
            'boy': np.random.normal(170, 10, n_samples),
            'kilo': np.random.normal(75, 15, n_samples),
        }
        
        # Clinical indicators
        data['sistolik_kan_basinci'] = np.random.normal(130, 20, n_samples)
        data['diastolik_kan_basinci'] = np.random.normal(80, 12, n_samples)
        data['kalp_atis_hizi'] = np.random.normal(75, 15, n_samples)
        data['kolesterol'] = np.random.normal(200, 40, n_samples)
        data['trigliserit'] = np.random.normal(150, 80, n_samples)
        data['hdl_kolesterol'] = np.random.normal(50, 15, n_samples)
        data['ldl_kolesterol'] = np.random.normal(120, 35, n_samples)
        
        # Lifestyle factors
        data['sigara_icme'] = np.random.choice(['Evet', 'Hayir'], n_samples, p=[0.3, 0.7])
        data['alkol_tuketimi'] = np.random.choice(['Yuksek', 'Orta', 'Dusuk'], n_samples, p=[0.2, 0.3, 0.5])
        data['egzersiz_sikligi'] = np.random.choice(['Yuksek', 'Orta', 'Dusuk'], n_samples, p=[0.2, 0.4, 0.4])
        data['tuz_tuketimi'] = np.random.choice(['Yuksek', 'Orta', 'Dusuk'], n_samples, p=[0.3, 0.4, 0.3])
        
        # Family history
        data['aile_hipertansiyon'] = np.random.choice(['Evet', 'Hayir'], n_samples, p=[0.4, 0.6])
        data['diyabet_gecmisi'] = np.random.choice(['Evet', 'Hayir'], n_samples, p=[0.2, 0.8])
        
        # Stress and sleep
        data['stres_seviyesi'] = np.random.choice(['Yuksek', 'Orta', 'Dusuk'], n_samples, p=[0.3, 0.4, 0.3])
        data['uyku_suresi'] = np.random.normal(7.5, 1.5, n_samples)
        
        # Target variable (hypertension risk) - create realistic relationships
        df = pd.DataFrame(data)
        
        # Hypertension risk calculation (realistic factors)
        risk_score = 0
        
        # Age factor
        risk_score += np.where(df['yas'] > 65, 2, np.where(df['yas'] > 50, 1, 0))
        
        # Gender factor (higher risk in men)
        risk_score += np.where(df['cinsiyet'] == 'Erkek', 1, 0)
        
        # BMI factor
        risk_score += np.where(df['vucut_kitle_indeksi'] > 30, 2, np.where(df['vucut_kitle_indeksi'] > 25, 1, 0))
        
        # Blood pressure factor
        risk_score += np.where(df['sistolik_kan_basinci'] > 140, 3, np.where(df['sistolik_kan_basinci'] > 130, 1, 0))
        risk_score += np.where(df['diastolik_kan_basinci'] > 90, 2, np.where(df['diastolik_kan_basinci'] > 80, 1, 0))
        
        # Cholesterol factor
        risk_score += np.where(df['kolesterol'] > 240, 1, 0)
        risk_score += np.where(df['ldl_kolesterol'] > 160, 1, 0)
        
        # Lifestyle factors
        risk_score += np.where(df['sigara_icme'] == 'Evet', 2, 0)
        risk_score += np.where(df['alkol_tuketimi'] == 'Yuksek', 1, 0)
        risk_score += np.where(df['egzersiz_sikligi'] == 'Dusuk', 1, 0)
        risk_score += np.where(df['tuz_tuketimi'] == 'Yuksek', 1, 0)
        
        # Family history
        risk_score += np.where(df['aile_hipertansiyon'] == 'Evet', 2, 0)
        risk_score += np.where(df['diyabet_gecmisi'] == 'Evet', 1, 0)
        
        # Stress factor
        risk_score += np.where(df['stres_seviyesi'] == 'Yuksek', 1, 0)
        risk_score += np.where(df['uyku_suresi'] < 6, 1, 0)
        
        # Add random noise
        noise = np.random.normal(0, 1, n_samples)
        risk_score = risk_score + noise
        
        # Risk categories
        df['hipertansiyon_riski'] = pd.cut(risk_score, 
                                         bins=[-np.inf, 8, 15, np.inf], 
                                         labels=['Dusuk', 'Orta', 'Yuksek'])
        
        return df
    
    def feature_engineering(self, df):
        """
        Feature engineering operations
        """
        df_eng = df.copy()
        
        # BMI categories
        df_eng['bmi_kategori'] = pd.cut(df_eng['vucut_kitle_indeksi'], 
                                      bins=[0, 18.5, 25, 30, np.inf], 
                                      labels=['Zayif', 'Normal', 'Fazla_Kilolu', 'Obez'])
        
        # Blood pressure categories
        df_eng['kan_basinci_kategori'] = pd.cut(df_eng['sistolik_kan_basinci'],
                                              bins=[0, 120, 130, 140, np.inf],
                                              labels=['Normal', 'Yuksek_Normal', 'Hipertansiyon_Evre1', 'Hipertansiyon_Evre2'])
        
        # Cholesterol ratio
        df_eng['kolesterol_oran'] = df_eng['ldl_kolesterol'] / df_eng['hdl_kolesterol']
        
        # Age categories
        df_eng['yas_kategori'] = pd.cut(df_eng['yas'],
                                      bins=[0, 35, 50, 65, np.inf],
                                      labels=['Genc', 'Orta_Yas', 'Ileri_Yas', 'Yasli'])
        
        # Risk score calculation
        df_eng['risk_skoru'] = (
            np.where(df_eng['yas'] > 65, 2, np.where(df_eng['yas'] > 50, 1, 0)) +
            np.where(df_eng['cinsiyet'] == 'Erkek', 1, 0) +
            np.where(df_eng['vucut_kitle_indeksi'] > 30, 2, np.where(df_eng['vucut_kitle_indeksi'] > 25, 1, 0)) +
            np.where(df_eng['sistolik_kan_basinci'] > 140, 2, np.where(df_eng['sistolik_kan_basinci'] > 130, 1, 0)) +
            np.where(df_eng['sigara_icme'] == 'Evet', 2, 0) +
            np.where(df_eng['aile_hipertansiyon'] == 'Evet', 2, 0)
        )
        
        # Interaction features
        df_eng['yas_bmi_etkilesim'] = df_eng['yas'] * df_eng['vucut_kitle_indeksi']
        df_eng['kan_basinci_bmi_etkilesim'] = df_eng['sistolik_kan_basinci'] * df_eng['vucut_kitle_indeksi']
        
        return df_eng
    
    def prepare_data(self, df):
        """
        Prepare data for model
        """
        # Encode categorical variables
        categorical_columns = df.select_dtypes(include=['object', 'category']).columns
        
        for col in categorical_columns:
            if col != 'hipertansiyon_riski':  # Don't encode target variable
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])
                self.label_encoders[col] = le
        
        # Encode target variable
        target_encoder = LabelEncoder()
        y = target_encoder.fit_transform(df['hipertansiyon_riski'])
        self.label_encoders['hipertansiyon_riski'] = target_encoder
        
        # Feature matrix
        feature_columns = [col for col in df.columns if col != 'hipertansiyon_riski']
        X = df[feature_columns]
        
        return X, y
    
    def train_model(self, X, y):
        """
        Train Decision Tree model
        """
        # Split data into train and test sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        # Hyperparameter optimization
        param_grid = {
            'max_depth': [3, 5, 7, 10, None],
            'min_samples_split': [2, 5, 10, 20],
            'min_samples_leaf': [1, 2, 4, 8],
            'criterion': ['gini', 'entropy']
        }
        
        dt = DecisionTreeClassifier(random_state=42)
        grid_search = GridSearchCV(dt, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        self.model = grid_search.best_estimator_
        
        # Predict on test set
        y_pred = self.model.predict(X_test)
        
        # Model performance
        print("En Iyi Parametreler:", grid_search.best_params_)
        print("\nModel Performansi:")
        print(f"Dogruluk: {accuracy_score(y_test, y_pred):.4f}")
        
        print("\nSiniflandirma Raporu:")
        print(classification_report(y_test, y_pred))
        
        # Feature importance
        self.feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return X_train, X_test, y_train, y_test, y_pred
    
    def visualize_results(self, X, y, y_pred):
        """
        Visualize results
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Hipertansiyon Riski Tahmini - Analiz Sonuclari', fontsize=16, fontweight='bold')
        
        # 1. Feature importance
        top_features = self.feature_importance.head(10)
        axes[0, 0].barh(range(len(top_features)), top_features['importance'])
        axes[0, 0].set_yticks(range(len(top_features)))
        axes[0, 0].set_yticklabels(top_features['feature'])
        axes[0, 0].set_title('En Onemli Ozellikler')
        axes[0, 0].set_xlabel('Onem Skoru')
        
        # 2. Confusion Matrix
        cm = confusion_matrix(y, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1])
        axes[0, 1].set_title('Karisiklik Matrisi')
        axes[0, 1].set_xlabel('Tahmin Edilen')
        axes[0, 1].set_ylabel('Gercek')
        
        # 3. Risk distribution
        risk_counts = pd.Series(y).value_counts()
        axes[0, 2].pie(risk_counts.values, labels=risk_counts.index, autopct='%1.1f%%')
        axes[0, 2].set_title('Risk Kategorileri Dagilimi')
        
        # 4. Model performance
        accuracy = accuracy_score(y, y_pred)
        axes[1, 0].bar(['Dogruluk'], [accuracy])
        axes[1, 0].set_title(f'Model Dogrulugu: {accuracy:.3f}')
        axes[1, 0].set_ylim(0, 1)
        
        # 5. Feature importance bar plot
        top_5_features = self.feature_importance.head(5)
        axes[1, 1].bar(range(len(top_5_features)), top_5_features['importance'])
        axes[1, 1].set_xticks(range(len(top_5_features)))
        axes[1, 1].set_xticklabels(top_5_features['feature'], rotation=45, ha='right')
        axes[1, 1].set_title('En Onemli 5 Ozellik')
        axes[1, 1].set_ylabel('Onem Skoru')
        
        # 6. Risk distribution histogram
        axes[1, 2].hist(y, bins=3, alpha=0.7, edgecolor='black')
        axes[1, 2].set_title('Risk Kategorileri Histogrami')
        axes[1, 2].set_xlabel('Risk Kategorisi')
        axes[1, 2].set_ylabel('Frekans')
        
        plt.tight_layout()
        plt.savefig('hipertansiyon_analiz_sonuclari.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def predict_risk(self, patient_data):
        """
        Predict risk for new patient
        """
        if self.model is None:
            raise ValueError("Model henuz egitilmemis!")
        
        # Convert to DataFrame
        df_patient = pd.DataFrame([patient_data])
        
        # Apply same feature engineering
        df_patient = self.feature_engineering(df_patient)
        
        # Encode categorical variables
        for col, encoder in self.label_encoders.items():
            if col != 'hipertansiyon_riski' and col in df_patient.columns:
                df_patient[col] = encoder.transform(df_patient[col])
        
        # Make prediction
        risk_prediction = self.model.predict(df_patient)[0]
        risk_probability = self.model.predict_proba(df_patient)[0]
        
        # Return results
        risk_category = self.label_encoders['hipertansiyon_riski'].inverse_transform([risk_prediction])[0]
        
        return {
            'risk_kategori': risk_category,
            'risk_olasilik': dict(zip(self.label_encoders['hipertansiyon_riski'].classes_, risk_probability))
        }

def main():
    """
    Main function
    """
    print("Hipertansiyon Riski Tahmini - Klinik Gostergelerle")
    print("=" * 50)
    
    # Create model
    model = HipertansiyonTahmini()
    
    # Generate data
    print("Sentetik veri olusturuluyor...")
    df = model.generate_synthetic_data(1000)
    print(f"Veri boyutu: {df.shape}")
    
    # Feature engineering
    print("Ozellik muhendisligi uygulaniyor...")
    df_engineered = model.feature_engineering(df)
    print(f"Ozellik sayisi: {df_engineered.shape[1]}")
    
    # Prepare data
    print("Veri model icin hazirlaniyor...")
    X, y = model.prepare_data(df_engineered)
    print(f"Ozellik matrisi boyutu: {X.shape}")
    
    # Train model
    print("Model egitiliyor...")
    X_train, X_test, y_train, y_test, y_pred = model.train_model(X, y)
    
    # Visualize results
    print("Sonuclar gorsellestiriliyor...")
    model.visualize_results(y_test, y_test, y_pred)
    
    # Example prediction
    print("\nOrnek Tahmin:")
    sample_patient = {
        'yas': 60,
        'cinsiyet': 'Erkek',
        'vucut_kitle_indeksi': 28,
        'boy': 175,
        'kilo': 85,
        'sistolik_kan_basinci': 145,
        'diastolik_kan_basinci': 85,
        'kalp_atis_hizi': 80,
        'kolesterol': 220,
        'trigliserit': 180,
        'hdl_kolesterol': 45,
        'ldl_kolesterol': 140,
        'sigara_icme': 'Evet',
        'alkol_tuketimi': 'Orta',
        'egzersiz_sikligi': 'Dusuk',
        'tuz_tuketimi': 'Yuksek',
        'aile_hipertansiyon': 'Evet',
        'diyabet_gecmisi': 'Hayir',
        'stres_seviyesi': 'Yuksek',
        'uyku_suresi': 6.5
    }
    
    prediction = model.predict_risk(sample_patient)
    print(f"Risk Kategorisi: {prediction['risk_kategori']}")
    print("Risk Olasiliklari:")
    for category, probability in prediction['risk_olasilik'].items():
        print(f"  {category}: {probability:.3f}")
    
    # Save data as CSV
    df.to_csv('hipertansiyon_verisi.csv', index=False, encoding='utf-8')
    df_engineered.to_csv('hipertansiyon_verisi_ozellik_muhendisligi.csv', index=False, encoding='utf-8')
    
    print("\nVeri dosyalari kaydedildi:")
    print("- hipertansiyon_verisi.csv")
    print("- hipertansiyon_verisi_ozellik_muhendisligi.csv")
    print("- hipertansiyon_analiz_sonuclari.png")

if __name__ == "__main__":
    main()
