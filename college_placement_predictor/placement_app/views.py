from django.contrib import messages
from django.shortcuts import render, redirect, get_object_or_404
from django.http import HttpResponse
from django.template.loader import render_to_string
import json

from .forms import StudentRegistrationForm, StudentDataForm
from .ml_predictor import PlacementPredictionEngine
from .models import Student, PredictionResult, StudentData


def home(request):
    return render(request, 'placement_app/home.html')


def register_student(request):
    if request.method == 'POST':
        form = StudentRegistrationForm(request.POST)
        if form.is_valid():
            student = form.save()
            request.session['student_id'] = str(student.id)
            messages.success(request, 'Registration successful! Please enter your academic details.')
            return redirect('placement_app:student_data')
    else:
        form = StudentRegistrationForm()

    return render(request, 'placement_app/register.html', {'form': form})


def student_data(request):
    student_id = request.session.get('student_id')
    if not student_id:
        messages.error(request, 'Please register first.')
        return redirect('placement_app:register_student')

    student = get_object_or_404(Student, id=student_id)

    if request.method == 'POST':
        form = StudentDataForm(request.POST)
        if form.is_valid():
            try:
                student_data = form.save(commit=False)
                student_data.student = student
                student_data.save()

                predictor = PlacementPredictionEngine()
                prediction_result = predictor.predict(
                    student_data.cgpa,
                    student_data.projects,
                    student_data.certifications,
                    student_data.internships,
                    student_data.tech_skills_score,
                    student_data.soft_skills_score,
                    student_data.hackathons
                )

                prediction = PredictionResult.objects.create(
                    student=student,
                    placement_probability=prediction_result['probability'],
                    placement_status=prediction_result['status'],
                    confidence_score=prediction_result['confidence'],
                    rf_prediction=prediction_result['individual_predictions']['rf'],
                    xgb_prediction=prediction_result['individual_predictions']['xgb'],
                    lgb_prediction=prediction_result['individual_predictions']['lgb'],
                    dnn_prediction=prediction_result['individual_predictions']['dnn']
                )

                request.session['prediction_id'] = prediction.id
                return redirect('placement_app:prediction_result')
            except Exception as e:
                print('Prediction error:', e)
                messages.error(request, f'Prediction error: {e}')
        else:
            print('Form errors:', form.errors)
            messages.error(request, f'Form errors: {form.errors}')
    else:
        form = StudentDataForm()

    return render(request, 'placement_app/student_data.html', {'form': form, 'student': student})

def prediction_result(request):
    prediction_id=request.session.get('prediction_id')
    if not prediction_id:
        messages.error(request,"No prediction found.")
        return redirect('home')

    prediction=get_object_or_404(PredictionResult,id=prediction_id)
    student_data=prediction.student.studentdata

    predictor=PlacementPredictionEngine()
    recommendations=predictor.get_recommendations(student_data.cgpa,
                                                  student_data.projects,
                                                  student_data.certifications,
                                                  student_data.internships,
                                                  student_data.tech_skills_score,
                                                  student_data.soft_skills_score,
                                                  student_data.hackathons)

    context={
        'prediction':prediction,
        'student':prediction.student,
        'student_data':student_data,
        'recommendations':recommendations
    }

    return render(request,'placement_app/result.html',context)

def admin_dashboard(request):
    students=Student.objects.all().order_by('-created_at')
    predictions=PredictionResult.objects.all().order_by('-created_at')

    total_students=students.count()
    total_predictions=predictions.count()
    high_chance_predictions=predictions.filter(placement_status='High Chances').count()

    context={
        'students':students,
        'predictions':predictions,
        'total_students':total_students,
        'total_predictions':total_predictions,
        'high_chance_predictions':high_chance_predictions
    }

    return  render(request,'placement_app/admin_dashboard.html',context)

def student_detail(request, student_id):
    student = get_object_or_404(Student, id=student_id)

    try:
        student_data = student.studentdata
        predictions = PredictionResult.objects.filter(student=student).order_by('-created_at')

        context = {
            'student': student,
            'student_data': student_data,
            'predictions': predictions,
        }

        return render(request, 'placement_app/student_detail.html', context)
    except StudentData.DoesNotExist:
        messages.error(request, 'No academic data found for this student.')
        return redirect('placement_app:admin_dashboard')

def download_student_report(request, student_id):
    student = get_object_or_404(Student, id=student_id)

    try:
        student_data = student.studentdata
        predictions = PredictionResult.objects.filter(student=student).order_by('-created_at')

        report_data = {
            'student_info': {
                'name': student.full_name,
                'enrollment_number': student.enrollment_number,
                'email': student.email,
                'contact_number': student.contact_number,
                'registration_date': student.created_at.isoformat(),
            },
            'academic_data': {
                'cgpa': student_data.cgpa,
                'projects': student_data.projects,
                'certifications': student_data.certifications,
                'internships': student_data.internships,
                'tech_skills_score': student_data.tech_skills_score,
                'soft_skills_score': student_data.soft_skills_score,
                'hackathons': student_data.hackathons,
            },
            'predictions': []
        }

        for prediction in predictions:
            report_data['predictions'].append({
                'placement_probability': prediction.placement_probability,
                'placement_status': prediction.placement_status,
                'confidence_score': prediction.confidence_score,
                'rf_prediction': prediction.rf_prediction,
                'xgb_prediction': prediction.xgb_prediction,
                'lgb_prediction': prediction.lgb_prediction,
                'dnn_prediction': prediction.dnn_prediction,
                'prediction_date': prediction.created_at.isoformat(),
            })

        response = HttpResponse(
            json.dumps(report_data, indent=2),
            content_type='application/json'
        )
        response['Content-Disposition'] = f'attachment; filename="{student.enrollment_number}_report.json"'

        return response

    except StudentData.DoesNotExist:
        messages.error(request, 'No academic data found for this student.')
        return redirect('placement_app:admin_dashboard')
