# college_placement_predictor/placement/models.py
from django.db import models
from django.contrib.auth.models import User
import uuid


class Student(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    full_name = models.CharField(max_length=100)
    enrollment_number = models.CharField(max_length=20, unique=True)
    email = models.EmailField()
    contact_number = models.CharField(max_length=15)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.full_name} ({self.enrollment_number})"


class StudentData(models.Model):
    student = models.OneToOneField(Student, on_delete=models.CASCADE)
    cgpa = models.FloatField()
    projects = models.IntegerField()
    certifications = models.IntegerField()
    internships = models.IntegerField()
    tech_skills_score = models.IntegerField()
    soft_skills_score = models.IntegerField()
    hackathons = models.IntegerField()

    def __str__(self):
        return f"Data for {self.student.full_name}"


class PredictionResult(models.Model):
    student = models.ForeignKey(Student, on_delete=models.CASCADE)
    placement_probability = models.FloatField()
    placement_status = models.CharField(max_length=20)
    confidence_score = models.FloatField()
    rf_prediction = models.FloatField()
    xgb_prediction = models.FloatField()
    lgb_prediction = models.FloatField()
    dnn_prediction = models.FloatField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Prediction for {self.student.full_name}: {self.placement_probability:.2f}%"