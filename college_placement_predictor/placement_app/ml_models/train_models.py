import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split ,cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,classification_report
import xgboost as xgb
import lightgbm as lgb
import tensorflow as tf
from tensorflow import keras
import joblib
import os
from pathlib import Path

class PlacementPredictor:
    def __init__(self):
        self.rf_model=None
        self.xgb_model=None
        self.lgb_model=None
        self.dnn_model=None
        self.scaler=StandardScaler()
        self.feature_names=['CGPA','Projects','Certifications','Internships','Tech_Score','Soft_Skills','Hackathons']

    def generate_synthetic_data(self,n_samples=5000):
        np.random.seed(42)

        cgpa=np.random.normal(7.5,1.2,n_samples)
        cgpa=np.clip(cgpa,4.0,10.0)

        projects=np.random.normal(3,n_samples)
        certifications=np.random.poisson(2,n_samples)
        internships=np.random.poisson(1.5,n_samples)
        tech_score=np.random.normal(70,15,n_samples)
        tech_score=np.clip(tech_score,0,100)
        soft_skills=np.random.normal(75,12,n_samples)
        hackathons=np.random.poisson(2,n_samples)

        #  placement prob based on the weighted features

        placement_prob=(0.25*(cgpa/10)+0.15*np.minimum(projects/5,1)+0.15*np.minimum(certifications/3,1)+0.15*np.minimum(internships/2,1)+0.15*(tech_score/100)+0.10*(soft_skills/100)+0.05*np.minimum(hackathons/3,1))\

        placement_prob+=np.random.normal(0,0.1,n_samples)
        placed=(placement_prob>0.6).astype(int)


        data=pd.DataFrame({
            'CGPA':cgpa,
            'Projects':projects,
            'Certifications':certifications,
            'Internships':internships,
            'Tech_Score':tech_score,
            'Soft_Skills':soft_skills,
            'Hackathons':hackathons,
            'Placed':placed
        })

        return data
    def train_model(self,data_path=None):
        if data_path and os.path.exists(data_path):
            df=pd.read_csv(data_path)
        else:
            print("Generating synthetic training data")
            df=self.generate_synthetic_data()

        X=df[self.feature_names]
        y=df['Placed']

        X_scaled=self.scaler.fit_transform(X)

        X_train,X_test,y_train,y_test=train_test_split(X_scaled,y,test_size=0.2,random_state=42)