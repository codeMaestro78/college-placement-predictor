import os
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class PlacementPredictor:
    def __init__(self):
        self.rf_model = None
        self.xgb_model = None
        self.lgb_model = None
        self.dnn_model = None
        self.scaler = StandardScaler()
        self.feature_names = ['CGPA', 'Projects', 'Certifications', 'Internships', 'Tech_Score', 'Soft_Skills', 'Hackathons']

    def generate_synthetic_data(self, n_samples=10000):
        """Generate more realistic synthetic data with better distributions"""
        np.random.seed(42)

        # More realistic CGPA distribution (normally between 6-9)
        cgpa = np.random.normal(7.5, 1.0, n_samples)
        cgpa = np.clip(cgpa, 4.0, 10.0)

        # Fix the projects variable - it was missing the second parameter
        projects = np.random.poisson(3, n_samples)
        projects = np.clip(projects, 0, 10)  # Cap at reasonable number

        certifications = np.random.poisson(2, n_samples)
        certifications = np.clip(certifications, 0, 8)

        internships = np.random.poisson(1.5, n_samples)
        internships = np.clip(internships, 0, 5)

        # Tech skills with more realistic distribution
        tech_score = np.random.beta(2, 2, n_samples) * 100
        tech_score = np.clip(tech_score, 20, 100)

        # Soft skills correlated with tech skills but with variation
        soft_skills = tech_score * 0.7 + np.random.normal(20, 10, n_samples)
        soft_skills = np.clip(soft_skills, 30, 100)

        hackathons = np.random.poisson(1.8, n_samples)
        hackathons = np.clip(hackathons, 0, 8)

        # More realistic placement probability calculation
        # Normalize features for probability calculation
        cgpa_norm = (cgpa - 4) / 6  # Scale to 0-1
        projects_norm = np.minimum(projects / 5, 1)
        cert_norm = np.minimum(certifications / 4, 1)
        intern_norm = np.minimum(internships / 3, 1)
        tech_norm = tech_score / 100
        soft_norm = soft_skills / 100
        hack_norm = np.minimum(hackathons / 4, 1)

        # Better weighted combination with more realistic weights
        placement_prob = (
            0.30 * cgpa_norm +           # CGPA is most important
            0.20 * projects_norm +       # Projects are very important
            0.15 * intern_norm +         # Internships matter a lot
            0.15 * tech_norm +           # Technical skills
            0.10 * cert_norm +           # Certifications
            0.05 * soft_norm +           # Soft skills
            0.05 * hack_norm             # Hackathons
        )

        # Add some realistic noise and non-linear effects
        placement_prob += np.random.normal(0, 0.08, n_samples)

        # Add interaction effects (high CGPA + high projects = bonus)
        interaction_bonus = 0.1 * cgpa_norm * projects_norm
        placement_prob += interaction_bonus

        # Ensure probability is between 0 and 1
        placement_prob = np.clip(placement_prob, 0, 1)

        # Create binary target with threshold around 0.55 for better balance
        placed = (placement_prob > 0.55).astype(int)

        data = pd.DataFrame({
            'CGPA': cgpa,
            'Projects': projects,
            'Certifications': certifications,
            'Internships': internships,
            'Tech_Score': tech_score,
            'Soft_Skills': soft_skills,
            'Hackathons': hackathons,
            'Placed': placed
        })

        print(f"Dataset created with {n_samples} samples")
        print(f"Placement rate: {placed.mean():.2%}")
        print(f"Feature correlations with placement:")
        for feature in self.feature_names:
            corr = data[feature].corr(data['Placed'])
            print(f"  {feature}: {corr:.3f}")

        return data

    def train_model(self, data_path=None):
        """Train all models with improved hyperparameters and evaluation"""
        if data_path and os.path.exists(data_path):
            df = pd.read_csv(data_path)
            print(f"Loaded data from {data_path}")
        else:
            print("Generating synthetic training data...")
            df = self.generate_synthetic_data()

        X = df[self.feature_names]
        y = df['Placed']

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )

        print(f"Training set size: {len(X_train)}")
        print(f"Test set size: {len(X_test)}")
        print(f"Training set placement rate: {y_train.mean():.2%}")

        results = {}

        # Train Random Forest with better hyperparameters
        print("\nTraining Random Forest...")
        self.rf_model = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        self.rf_model.fit(X_train, y_train)
        rf_pred = self.rf_model.predict(X_test)
        rf_score = accuracy_score(y_test, rf_pred)
        rf_auc = roc_auc_score(y_test, self.rf_model.predict_proba(X_test)[:, 1])
        print(f"Random Forest - Accuracy: {rf_score:.4f}, AUC: {rf_auc:.4f}")
        results['rf'] = {'accuracy': rf_score, 'auc': rf_auc}

        # Train XGBoost with better hyperparameters
        print("\nTraining XGBoost...")
        self.xgb_model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric='logloss'
        )
        self.xgb_model.fit(X_train, y_train)
        xgb_pred = self.xgb_model.predict(X_test)
        xgb_score = accuracy_score(y_test, xgb_pred)
        xgb_auc = roc_auc_score(y_test, self.xgb_model.predict_proba(X_test)[:, 1])
        print(f"XGBoost - Accuracy: {xgb_score:.4f}, AUC: {xgb_auc:.4f}")
        results['xgb'] = {'accuracy': xgb_score, 'auc': xgb_auc}

        # Train LightGBM with better hyperparameters
        print("\nTraining LightGBM...")
        self.lgb_model = lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1
        )
        self.lgb_model.fit(X_train, y_train)
        lgb_pred = self.lgb_model.predict(X_test)
        lgb_score = accuracy_score(y_test, lgb_pred)
        lgb_auc = roc_auc_score(y_test, self.lgb_model.predict_proba(X_test)[:, 1])
        print(f"LightGBM - Accuracy: {lgb_score:.4f}, AUC: {lgb_auc:.4f}")
        results['lgb'] = {'accuracy': lgb_score, 'auc': lgb_auc}

        # Train Deep Neural Network with better architecture
        print("\nTraining Deep Neural Network...")
        self.dnn_model = keras.Sequential([
            keras.layers.Dense(256, activation='relu', input_shape=(len(self.feature_names),)),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(128, activation='relu'),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(32, activation='relu'),
            keras.layers.Dense(1, activation='sigmoid')
        ])

        self.dnn_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

        # Callbacks for better training
        early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.0001)

        # Train with validation split
        history = self.dnn_model.fit(
            X_train, y_train,
            epochs=100,
            batch_size=64,
            validation_split=0.2,
            callbacks=[early_stopping, reduce_lr],
            verbose=0
        )

        # Evaluate DNN
        dnn_pred = (self.dnn_model.predict(X_test) > 0.5).astype(int)
        dnn_score = accuracy_score(y_test, dnn_pred)
        dnn_auc = roc_auc_score(y_test, self.dnn_model.predict(X_test))
        print(f"DNN - Accuracy: {dnn_score:.4f}, AUC: {dnn_auc:.4f}")
        results['dnn'] = {'accuracy': dnn_score, 'auc': dnn_auc}

        # Print feature importance for tree-based models
        print("\nFeature Importance (Random Forest):")
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.rf_model.feature_importances_
        }).sort_values('importance', ascending=False)
        for _, row in feature_importance.iterrows():
            print(f"  {row['feature']}: {row['importance']:.3f}")

        print("\nOverall Model Performance Summary:")
        for model_name, metrics in results.items():
            print(f"{model_name.upper()}: Accuracy={metrics['accuracy']:.4f}, AUC={metrics['auc']:.4f}")

        return results

    def save_models(self, model_dir):
        """Save all trained models"""
        os.makedirs(model_dir, exist_ok=True)

        # Save sklearn models
        joblib.dump(self.rf_model, os.path.join(model_dir, 'rf_model.pkl'))
        joblib.dump(self.xgb_model, os.path.join(model_dir, 'xgb_model.pkl'))
        joblib.dump(self.lgb_model, os.path.join(model_dir, 'lgb_model.pkl'))
        joblib.dump(self.scaler, os.path.join(model_dir, 'scaler.pkl'))

        # Save DNN model
        self.dnn_model.save(os.path.join(model_dir, 'dnn_model.h5'))

        print(f"All models saved to {model_dir}")


# Training script
if __name__ == "__main__":
    print("Starting ML model training...")

    predictor = PlacementPredictor()
    scores = predictor.train_model()

    # Save models
    base_dir = Path(__file__).resolve().parent.parent
    model_dir = base_dir / 'static' / 'models'
    predictor.save_models(model_dir)

    print("\n" + "="*50)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*50)
    print("Models have been saved and are ready for use.")
