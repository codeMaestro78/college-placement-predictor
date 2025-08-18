import joblib
import numpy as np
import tensorflow as tf
from django.conf import settings


class PlacementPredictionEngine:
    def __init__(self):
        self.model_dir = settings.BASE_DIR / 'static' / 'models'
        self.rf_model = None
        self.xgb_model = None
        self.lgb_model = None
        self.dnn_model = None
        self.scaler = None
        self.load_models()

    def load_models(self):
        # load all trained models
        try:
            self.rf_model = joblib.load(self.model_dir / 'rf_model.pkl')
            self.xgb_model = joblib.load(self.model_dir / 'xgb_model.pkl')
            self.lgb_model = joblib.load(self.model_dir / 'lgb_model.pkl')
            self.scaler = joblib.load(self.model_dir / 'scaler.pkl')
            self.dnn_model = tf.keras.models.load_model(self.model_dir / 'dnn_model.pkl')
        except Exception as e:
            print(f"Error loading models : {e}")
            self._create_dummy_models()

    def _create_dummy_models(self):
        # for the testing purpose
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler
        import xgboost as xgb
        import lightgbm as lgb

        self.rf_model = RandomForestClassifier(n_estimators=10, random_state=42)
        self.xgb_model = xgb.XGBClassifier(n_estimators=10, random_state=42)
        self.lgb_model = lgb.LGBMClassifier(n_estimators=10, random_state=42, verbose=-1)
        self.scaler = StandardScaler()

        X_dummy = np.random.rand(100, 7)
        y_dummy = np.random.randint(0, 2, 100)
        X_scaled = self.scaler.fit_transform(X_dummy)

        self.rf_model.fit(X_scaled, y_dummy)
        self.xgb_model.fit(X_scaled, y_dummy)
        self.lgb_model.fit(X_scaled, y_dummy)

    def preduct(self, cgpa, projects, certifications, internships, tech_skills, soft_skills, hackathons):
        # predictions
        features = np.array([[cgpa, projects, certifications, internships, tech_skills, soft_skills, hackathons]])
        features_scaled = self.scaler.transform(features)

        #             individual predictions
        rf_prob = self.rf_model.predict_proba(features_scaled)[0][1]
        xgb_prob = self.xgb_model.predict_proba(features_scaled)[0][1]
        lgb_prob = self.lgb_model.predict_proba(features_scaled)[0][1]

        #             dnn predictions
        dnn_prob = 0.5
        if self.dnn_model:
            try:
                dnn_prob = float(self.dnn_model.predict(features_scaled)[0][0])
            except:
                pass

        weights = [0.3, 0.3, 0.25, 0.15]
        ensemble_prob = (weights[0] * rf_prob + weights[1] * xgb_prob + weights[2] * lgb_prob + weights[3] * dnn_prob)

        #         confidence calculations
        predictions = [rf_prob, xgb_prob, lgb_prob, dnn_prob]
        confidence = 1.0 - np.std(predictions)

#         status
        if ensemble_prob > 0.7:
            status= "High chances"
        elif ensemble_prob>=0.4:
            status= "Moderate chances"
        else :
            status = "Low chances"

        return {
            'probability':round(ensemble_prob*100,2),
            'status':status,
            'confidence':round(confidence*100,2),
            'individual_predictions':{
                'rf':round(rf_prob*100,2),
                'xgb':round(xgb_prob*100,2),
                'lgb':round(lgb_prob*100,2),
                'dnn':round(dnn_prob*100,2)
            }
        }

    def get_recommendations(self,cgpa,projects,certifications,internships,tech_skills,soft_skills,hackathons):
        recommendations=[]
        if cgpa<7.0:
            recommendations.append({
                'category':'Academic Performance',
                'suggestion':'Focus on improving your CGPA through better study habits and seeking help from professors.',
                'priority':'High'
            })
        if projects <3:
            recommendations.append({
                'category':'Projects',
                'suggestions':'Build more projects showcasing different technologies and upload them to GitHub.',
                'priority':'High'
            })

        if certifications <2:
            recommendations.append({
                'category': 'Certifications',
                'suggestion': 'Obtain industry-relevant certifications from platforms like Coursera, edX, or Udemy.',
                'priority': 'Medium'
            })
        if internships == 0:
            recommendations.append({
                'category': 'Experience',
                'suggestion': 'Apply for internships to gain practical experience and industry exposure.',
                'priority': 'High'
            })
        if tech_skills <70:
            recommendations.append({
                'category': 'Technical Skills',
                'suggestion': 'Improve technical skills through coding practice, open-source contributions, and learning new technologies.',
                'priority': 'High'
            })
        if soft_skills <70:
            recommendations.append({
                'category': 'Soft Skills',
                'suggestion': 'Develop communication, teamwork, and leadership skills through group projects and presentations.',
                'priority': 'Medium'
            })
        if hackathons < 2:
            recommendations.append({
                'category': 'Competitive Programming',
                'suggestion': 'Participate in hackathons and coding competitions to showcase problem-solving abilities.',
                'priority': 'Medium'
            })
        return  recommendations