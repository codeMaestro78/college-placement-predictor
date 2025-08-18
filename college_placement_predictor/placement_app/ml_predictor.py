import joblib
import numpy as np
import tensorflow as tf
from django.conf import settings
import os


class PlacementPredictionEngine:
    def __init__(self):
        self.model_dir = settings.BASE_DIR / 'placement_app' / 'static' / 'models'
        self.rf_model = None
        self.xgb_model = None
        self.lgb_model = None
        self.dnn_model = None
        self.scaler = None
        self.load_models()

    def load_models(self):
        try:
            print(f"Loading models from: {self.model_dir}")

            self.rf_model = joblib.load(self.model_dir / 'rf_model.pkl')
            self.xgb_model = joblib.load(self.model_dir / 'xgb_model.pkl')
            self.lgb_model = joblib.load(self.model_dir / 'lgb_model.pkl')
            self.scaler = joblib.load(self.model_dir / 'scaler.pkl')

            dnn_path = self.model_dir / 'dnn_model.h5'
            if dnn_path.exists():
                self.dnn_model = tf.keras.models.load_model(dnn_path)
            else:
                print(f"DNN model not found at {dnn_path}")
                self.dnn_model = None

            print("All models loaded successfully!")

        except Exception as e:
            print(f"Error loading models: {e}")
            print("Creating dummy models for testing...")
            self._create_dummy_models()

    def _create_dummy_models(self):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler
        import xgboost as xgb
        import lightgbm as lgb

        self.rf_model = RandomForestClassifier(n_estimators=50, random_state=42, max_depth=10)
        self.xgb_model = xgb.XGBClassifier(n_estimators=50, random_state=42, max_depth=6)
        self.lgb_model = lgb.LGBMClassifier(n_estimators=50, random_state=42, max_depth=6, verbose=-1)
        self.scaler = StandardScaler()

        X_dummy = np.random.rand(1000, 7)
        y_dummy = ((X_dummy[:, 0] * 0.3 + X_dummy[:, 1] * 0.2 + X_dummy[:, 2] * 0.15 +
                   X_dummy[:, 3] * 0.15 + X_dummy[:, 4] * 0.1 + X_dummy[:, 5] * 0.05 +
                   X_dummy[:, 6] * 0.05) > 0.5).astype(int)

        X_scaled = self.scaler.fit_transform(X_dummy)

        self.rf_model.fit(X_scaled, y_dummy)
        self.xgb_model.fit(X_scaled, y_dummy)
        self.lgb_model.fit(X_scaled, y_dummy)

        print("Dummy models created and trained.")

    def predict(self, cgpa, projects, certifications, internships, tech_skills, soft_skills, hackathons):
        features = np.array([[cgpa, projects, certifications, internships, tech_skills, soft_skills, hackathons]])

        if not (4.0 <= cgpa <= 10.0):
            cgpa = np.clip(cgpa, 4.0, 10.0)
        if not (0 <= tech_skills <= 100):
            tech_skills = np.clip(tech_skills, 0, 100)
        if not (0 <= soft_skills <= 100):
            soft_skills = np.clip(soft_skills, 0, 100)

        features_scaled = self.scaler.transform(features)

        rf_prob = self.rf_model.predict_proba(features_scaled)[0][1]
        xgb_prob = self.xgb_model.predict_proba(features_scaled)[0][1]
        lgb_prob = self.lgb_model.predict_proba(features_scaled)[0][1]

        dnn_prob = 0.5
        if self.dnn_model:
            try:
                dnn_pred = self.dnn_model.predict(features_scaled, verbose=0)
                dnn_prob = float(dnn_pred[0][0])
            except Exception as e:
                print(f"DNN prediction error: {e}")
                dnn_prob = (rf_prob + xgb_prob + lgb_prob) / 3

        weights = {
            'rf': 0.25,
            'xgb': 0.35,
            'lgb': 0.30,
            'dnn': 0.10
        }

        ensemble_prob = (
            weights['rf'] * rf_prob +
            weights['xgb'] * xgb_prob +
            weights['lgb'] * lgb_prob +
            weights['dnn'] * dnn_prob
        )

        predictions = [rf_prob, xgb_prob, lgb_prob, dnn_prob]
        mean_pred = np.mean(predictions)
        std_pred = np.std(predictions)

        confidence = max(0.5, min(0.95, 1.0 - (std_pred * 2)))

        if ensemble_prob >= 0.75:
            status = "High Chances"
        elif ensemble_prob >= 0.55:
            status = "Moderate Chances"
        elif ensemble_prob >= 0.35:
            status = "Low Chances"
        else:
            status = "Very Low Chances"

        return {
            'probability': round(ensemble_prob * 100, 2),
            'status': status,
            'confidence': round(confidence * 100, 2),
            'individual_predictions': {
                'rf': round(rf_prob * 100, 2),
                'xgb': round(xgb_prob * 100, 2),
                'lgb': round(lgb_prob * 100, 2),
                'dnn': round(dnn_prob * 100, 2)
            }
        }

    def get_recommendations(self, cgpa, projects, certifications, internships, tech_skills, soft_skills, hackathons):
        recommendations = []

        if cgpa < 6.5:
            recommendations.append({
                'category': 'Academic Performance',
                'suggestion': 'Your CGPA is below average. Focus on improving grades through better study habits, seeking help from professors, and considering retaking courses if possible.',
                'priority': 'High',
                'impact': 'Very High'
            })
        elif cgpa < 7.5:
            recommendations.append({
                'category': 'Academic Performance',
                'suggestion': 'Your CGPA is decent but can be improved. Aim for consistent performance and consider advanced courses to boost your GPA.',
                'priority': 'Medium',
                'impact': 'High'
            })

        if projects < 2:
            recommendations.append({
                'category': 'Projects',
                'suggestion': 'Build at least 3-5 substantial projects showcasing different technologies. Include web development, mobile apps, or data science projects. Upload them to GitHub with proper documentation.',
                'priority': 'High',
                'impact': 'Very High'
            })
        elif projects < 4:
            recommendations.append({
                'category': 'Projects',
                'suggestion': 'Add 1-2 more advanced projects with real-world applications. Consider contributing to open-source projects or building projects that solve actual problems.',
                'priority': 'Medium',
                'impact': 'High'
            })

        if certifications < 2:
            recommendations.append({
                'category': 'Certifications',
                'suggestion': 'Obtain industry-relevant certifications from platforms like AWS, Google Cloud, Microsoft Azure, or specialized courses on Coursera, edX, or Udemy in your field of interest.',
                'priority': 'Medium',
                'impact': 'Medium'
            })

        if internships == 0:
            recommendations.append({
                'category': 'Experience',
                'suggestion': 'Internships are crucial for placement. Apply for summer/winter internships, participate in company programs, or consider virtual internships. Even short-term projects with startups can help.',
                'priority': 'High',
                'impact': 'Very High'
            })

        if tech_skills < 70:
            recommendations.append({
                'category': 'Technical Skills',
                'suggestion': 'Strengthen your technical foundation through coding practice on platforms like LeetCode, HackerRank, or CodeChef. Learn in-demand technologies like Python, JavaScript, React, or data science tools.',
                'priority': 'High',
                'impact': 'Very High'
            })
        elif tech_skills < 85:
            recommendations.append({
                'category': 'Technical Skills',
                'suggestion': 'Your technical skills are good. Focus on advanced topics like system design, algorithms, or specialized frameworks in your domain.',
                'priority': 'Medium',
                'impact': 'Medium'
            })

        if soft_skills < 75:
            recommendations.append({
                'category': 'Soft Skills',
                'suggestion': 'Develop communication, teamwork, and leadership skills through group projects, presentations, clubs, or volunteering. These are highly valued by employers.',
                'priority': 'Medium',
                'impact': 'Medium'
            })

        if hackathons < 2:
            recommendations.append({
                'category': 'Competitive Programming',
                'suggestion': 'Participate in hackathons and coding competitions to showcase problem-solving abilities and learn to work under pressure. Join events like ACM ICPC, Google Code Jam, or local hackathons.',
                'priority': 'Medium',
                'impact': 'Medium'
            })

        prediction_result = self.predict(cgpa, projects, certifications, internships, tech_skills, soft_skills, hackathons)

        if prediction_result['probability'] < 40:
            recommendations.append({
                'category': 'Overall Strategy',
                'suggestion': 'Focus on the high-priority recommendations first: improve CGPA, build more projects, and gain internship experience. Consider extending your preparation timeline.',
                'priority': 'High',
                'impact': 'Very High'
            })
        elif prediction_result['probability'] < 70:
            recommendations.append({
                'category': 'Overall Strategy',
                'suggestion': 'You\'re on the right track! Focus on strengthening 2-3 key areas to significantly boost your placement chances.',
                'priority': 'Medium',
                'impact': 'High'
            })

        return recommendations
