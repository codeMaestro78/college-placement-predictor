import os

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
import joblib
from pathlib import Path


class PlacementPredictor:
    def __init__(self):
        self.rf_model = None
        self.xgb_model = None
        self.lgb_model = None
        self.dnn_model = None
        self.scaler = StandardScaler()
        self.feature_names = ['CGPA', 'Projects', 'Certifications', 'Internships', 'Tech_Score', 'Soft_Skills',
                              'Hackathons']

    def generate_synthetic_data(self, n_samples=5000):
        np.random.seed(42)

        cgpa = np.random.normal(7.5, 1.2, n_samples)
        cgpa = np.clip(cgpa, 4.0, 10.0)

        projects = np.random.normal(3, n_samples)
        certifications = np.random.poisson(2, n_samples)
        internships = np.random.poisson(1.5, n_samples)
        tech_score = np.random.normal(70, 15, n_samples)
        tech_score = np.clip(tech_score, 0, 100)
        soft_skills = np.random.normal(75, 12, n_samples)
        hackathons = np.random.poisson(2, n_samples)

        #  placement prob based on the weighted features

        placement_prob = (
                0.25 * (cgpa / 10) + 0.15 * np.minimum(projects / 5, 1) + 0.15 * np.minimum(certifications / 3,
                                                                                            1) + 0.15 * np.minimum(
            internships / 2, 1) + 0.15 * (tech_score / 100) + 0.10 * (soft_skills / 100) + 0.05 * np.minimum(
            hackathons / 3, 1))
        placement_prob += np.random.normal(0, 0.1, n_samples)
        placed = (placement_prob > 0.6).astype(int)

        data = pd.DataFrame(
            {'CGPA': cgpa, 'Projects': projects, 'Certifications': certifications, 'Internships': internships,
             'Tech_Score': tech_score, 'Soft_Skills': soft_skills, 'Hackathons': hackathons, 'Placed': placed})

        return data

    def train_model(self, data_path=None):
        if data_path and os.path.exists(data_path):
            df = pd.read_csv(data_path)
        else:
            print("Generating synthetic training data")
            df = self.generate_synthetic_data()

        X = df[self.feature_names]
        y = df['Placed']

        X_scaled = self.scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

        print("Training random forest ...")
        self.rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        self.rf_model.fit(X_train, y_train)
        rf_score = accuracy_score(y_test, self.rf_model.predict(X_test))
        print(f"Random forest accuracy :-  {rf_score:.4f}")

        #         Train xgboost
        print("Training xgboost ...")
        self.xgb_model = xgb.XGBClassifier(n_estimators=100, random_state=42, max_depth=6)
        self.xgb_model.fit(X_train, y_train)
        xgb_score = accuracy_score(y_test, self.xgb_model.predict(X_test))
        print(f"XGBoost accuracy :- {xgb_score:.4f}")

        #         train light gbm
        print("Training Lightgbm....")
        self.lgb_model = lgb.LGBMClassifier(n_estimators=100, random_state=42, max_depth=6, verbose=-1)
        lgb_score = accuracy_score(y_test, self.lgb_model.predict(X_test))
        print(f"LightGBM Accuracy :- {lgb_score:.4f}")

        #         Train deep nn
        self.dnn_model = keras.Sequential(
            [keras.layers.Dense(128, actication='relu', input_shape=(len(self.feature_names))),
             keras.layers.Dropout(0.3), keras.layers.Dense(64, activation='relu'), keras.layers.Dropout(0.3),
             keras.layers.Dense(32, activation='relu'), keras.layers.Dense(1, activation='sigmoid')
             ])
        self.dnn_model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])

        self.dnn_model.fit(X_train,y_train,epochs=50,batch_size=32,validation_split=0.2,verbose=0)
        dnn_score=self.dnn_model.evaluate(X_test,y_test,verbose=0)[1]
        print(f"DNN accuracy :- {dnn_score:.4f}")

        return {
            'rf_accuracy':rf_score,
            'xgb_score':xgb_score,
            'lgb_accuracy':lgb_score,
            'dnn_accuracy':dnn_score
        }

    def save_model(self,model_dir):
        os.makedirs(model_dir,exist_ok=True)

        joblib.dump(self.rf_model,os.path.join(model_dir,'rf_model.pkl'))
        joblib.dump(self.xgb_model,os.path.join(model_dir,'xgb_model.pkl'))
        joblib.dump(self.lgb_model,os.path.join(model_dir,'lgb_model.pkl'))
        joblib.dump(self.scaler,os.path.join(model_dir,'scaler.pkl'))

        self.dnn_model.save(os.path.join(model_dir,'dnn_model.h5'))
        print(f"Models saved to {model_dir}")


# train and save models
if __name__=="__main__":
    predictor=PlacementPredictor()
    scores=predictor.train_model()

#     saving models
base_dir=Path(__file__).resolve().parent.parent
model_dir=base_dir/'static'/'models'
predictor.save_model(model_dir)

print("Training completed and models saved")

