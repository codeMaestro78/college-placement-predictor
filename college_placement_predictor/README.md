# AI College Placement Predictor

A sophisticated Django-based web application that predicts college placement probability using advanced machine learning models including Random Forest, XGBoost, LightGBM, and Deep Neural Networks.

## Features

- **Multi-Model AI Prediction**: Ensemble of 4 ML models for accurate placement probability prediction
- **Student Registration & Data Management**: Complete student profile and academic data collection
- **Real-time Predictions**: Instant placement probability calculations with confidence scores
- **Personalized Recommendations**: AI-generated suggestions to improve placement chances
- **Admin Dashboard**: Comprehensive analytics and student management interface
- **Data Export**: Download detailed student reports in JSON format
- **Responsive Design**: Modern Bootstrap-based UI that works on all devices

## Tech Stack

- **Backend**: Django 5.0.0
- **Frontend**: HTML5, CSS3, Bootstrap 5.1.3, JavaScript
- **Database**: SQLite (development) / PostgreSQL (production ready)
- **Machine Learning**: TensorFlow, scikit-learn, XGBoost, LightGBM
- **Data Processing**: NumPy, Pandas
- **Visualization**: Chart.js, Font Awesome icons

## Project Structure

```
college_placement_predictor/
├── manage.py                          # Django management script
├── requirements.txt                   # Python dependencies
├── db.sqlite3                        # SQLite database
├── create_structure.py               # Project setup script
├── media/                            # User uploaded files (empty)
├── static/                           # Global static files
│   └── css/
│       └── style.css                 # Global styles
├── placement_app/                    # Main Django application
│   ├── __init__.py
│   ├── admin.py                      # Django admin configuration
│   ├── apps.py                       # App configuration
│   ├── forms.py                      # Django forms for data input
│   ├── models.py                     # Database models
│   ├── urls.py                       # App URL patterns
│   ├── views.py                      # View functions and logic
│   ├── ml_predictor.py              # ML prediction engine
│   ├── tests.py                      # Unit tests
│   ├── management/                   # Custom Django commands
│   │   └── commands/
│   ├── migrations/                   # Database migrations
│   │   ├── __init__.py
│   │   └── 0001_initial.py
│   ├── ml_models/                    # ML training scripts
│   │   └── train_models.py           # Model training and evaluation
│   ├── static/                       # App-specific static files
│   │   ├── models/                   # Trained ML models
│   │   │   ├── dnn_model.h5         # Deep Neural Network model
│   │   │   ├── lgb_model.pkl        # LightGBM model
│   │   │   ├── rf_model.pkl         # Random Forest model
│   │   │   ├── scaler.pkl           # Feature scaler
│   │   │   └── xgb_model.pkl        # XGBoost model
│   │   └── placement_app/
│   │       ├── css/                  # Custom CSS files
│   │       └── js/                   # Custom JavaScript files
│   └── templates/                    # HTML templates
│       └── placement_app/
│           ├── admin_dashboard.html  # Admin analytics dashboard
│           ├── base.html            # Base template
│           ├── home.html            # Landing page
│           ├── prediction_result.html # Prediction results page
│           ├── register.html        # Student registration
│           ├── result.html          # Alternative results page
│           ├── student_data.html    # Academic data input
│           └── student_detail.html  # Individual student details
└── predictor/                       # Django project configuration
    ├── __init__.py
    ├── asgi.py                      # ASGI configuration
    ├── settings.py                  # Django settings
    ├── urls.py                      # Project URL patterns
    └── wsgi.py                      # WSGI configuration
```

## Installation & Setup

### Prerequisites

- Python 3.8 or higher
- pip (Python package installer)
- Git (optional, for cloning)

### Step 1: Clone or Download the Project

```bash
# If using Git
git clone <repository-url>
cd college_placement_predictor

# Or download and extract the project files
```

### Step 2: Create Virtual Environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Database Setup

```bash
# Create and apply database migrations
python manage.py makemigrations
python manage.py migrate

# Create superuser (optional, for admin access)
python manage.py createsuperuser
```

### Step 5: Train ML Models (Optional)

```bash
# Train and save ML models (models are already included)
python placement_app/ml_models/train_models.py
```

### Step 6: Run Development Server

```bash
python manage.py runserver
```

The application will be available at: `http://localhost:8000`

## Usage Guide

### For Students

1. **Home Page**: Visit `http://localhost:8000` to see the landing page
2. **Registration**: Click "Start Prediction" to begin the registration process
3. **Academic Data**: Enter your CGPA, projects, certifications, internships, skills scores, and hackathons
4. **Get Prediction**: Submit the form to receive your placement probability and recommendations
5. **View Results**: See detailed predictions from multiple AI models and personalized improvement suggestions

### For Administrators

1. **Admin Dashboard**: Visit `http://localhost:8000/admin-dashboard/` for analytics
2. **Student Management**: View all registered students and their data
3. **Prediction Analytics**: Monitor prediction statistics and trends
4. **Export Data**: Download individual student reports
5. **Search & Filter**: Use the search functionality to find specific students

## API Endpoints

- `/` - Home page
- `/register/` - Student registration
- `/data/` - Academic data input
- `/result/` - Prediction results
- `/admin-dashboard/` - Admin analytics dashboard
- `/student/<uuid:student_id>/` - Individual student details
- `/student/<uuid:student_id>/download/` - Download student report

## Machine Learning Models

The system uses an ensemble of four advanced ML models:

1. **Random Forest**: 200 trees, max depth 15
   - Accuracy: ~81%
   - AUC: ~90%

2. **XGBoost**: Gradient boosting with optimized hyperparameters
   - Accuracy: ~80%
   - AUC: ~90%

3. **LightGBM**: Fast gradient boosting framework
   - Accuracy: ~81%
   - AUC: ~90%

4. **Deep Neural Network**: 5-layer architecture with batch normalization
   - Accuracy: ~82%
   - AUC: ~91%

### Model Features

The models use the following input features:
- CGPA (0-10 scale)
- Number of Projects
- Number of Certifications
- Number of Internships
- Technical Skills Score (0-100)
- Soft Skills Score (0-100)
- Number of Hackathons

## 🤝 Contributing

We welcome contributions from the community! Here's how you can help improve this project:

### Ways to Contribute

- 🐛 **Report Bugs**: Open an issue to report any bugs or unexpected behavior
- 💡 **Suggest Features**: Propose new features or improvements
- 📝 **Improve Documentation**: Help enhance the documentation
- 🛠 **Fix Issues**: Pick up any open issues and submit pull requests
- 🔍 **Code Review**: Review open pull requests
- 🌟 **Share the Project**: Star the repository to show your support

### Getting Started

1. Fork the repository
2. Create a new branch for your changes
3. Make your changes and test thoroughly
4. Submit a pull request with a clear description of your changes

### Code Style

- Follow PEP 8 for Python code
- Write clear, concise commit messages
- Add comments where necessary to explain complex logic
- Include docstrings for all functions and classes

### Reporting Issues

When reporting issues, please include:
- Steps to reproduce the issue
- Expected vs actual behavior
- Any relevant error messages
- Your environment details (OS, Python version, etc.)

### Pull Request Process

1. Ensure your code passes all tests
2. Update the documentation if necessary
3. Keep your pull requests focused and small if possible
4. Reference any related issues in your pull request description

### Prediction Output

- **Placement Probability**: Weighted ensemble prediction (0-100%)
- **Status Categories**: Very Low, Low, Moderate, High Chances
- **Confidence Score**: Model agreement indicator (50-95%)
- **Individual Model Predictions**: Breakdown by each model

## Database Schema

### Student Model
- `id`: UUID primary key
- `full_name`: Student's full name
- `enrollment_number`: Unique enrollment identifier
- `email`: Contact email
- `contact_number`: Phone number
- `created_at`: Registration timestamp

### StudentData Model
- `student`: One-to-one relationship with Student
- `cgpa`: Grade point average
- `projects`: Number of projects completed
- `certifications`: Number of certifications earned
- `internships`: Number of internships completed
- `tech_skills_score`: Self-assessed technical skills (0-100)
- `soft_skills_score`: Self-assessed soft skills (0-100)
- `hackathons`: Number of hackathons participated

### PredictionResult Model
- `student`: Foreign key to Student
- `placement_probability`: Final ensemble prediction
- `placement_status`: Categorical prediction result
- `confidence_score`: Model confidence indicator
- `rf_prediction`: Random Forest prediction
- `xgb_prediction`: XGBoost prediction
- `lgb_prediction`: LightGBM prediction
- `dnn_prediction`: Deep Neural Network prediction
- `created_at`: Prediction timestamp

## Configuration

### Django Settings

Key settings in `predictor/settings.py`:

```python
DEBUG = True  # Set to False in production
ALLOWED_HOSTS = []  # Add your domain in production
DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': BASE_DIR / 'db.sqlite3',
    }
}
```

### ML Model Configuration

Models are automatically loaded from `placement_app/static/models/`. To retrain:

1. Run `python placement_app/ml_models/train_models.py`
2. New models will be saved and automatically used

## Deployment

### Production Checklist

1. **Environment Variables**:
   ```bash
   export DEBUG=False
   export ALLOWED_HOSTS=yourdomain.com
   export SECRET_KEY=your-secret-key
   ```

2. **Database**: Switch to PostgreSQL or MySQL for production
3. **Static Files**: Configure static file serving
4. **Security**: Update security settings in Django
5. **Server**: Use Gunicorn + Nginx for production deployment

### Docker Deployment (Optional)

```dockerfile
FROM python:3.9
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["python", "manage.py", "runserver", "0.0.0.0:8000"]
```

## Troubleshooting

### Common Issues

1. **ImportError**: Ensure virtual environment is activated and dependencies installed
2. **Database Issues**: Run migrations with `python manage.py migrate`
3. **Model Loading Error**: Retrain models using the training script
4. **Static Files Not Loading**: Run `python manage.py collectstatic`

### Performance Optimization

- Use PostgreSQL for better performance
- Implement Redis caching for frequent predictions
- Optimize model loading with model caching
- Use CDN for static file delivery

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

For support, email your-email@example.com or open an issue in the repository.

## Acknowledgments

- Built with Django and modern ML libraries
- UI powered by Bootstrap and Font Awesome
- Charts rendered using Chart.js
- ML models trained using scikit-learn, XGBoost, LightGBM, and TensorFlow
