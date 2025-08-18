from django.contrib import messages
from django.shortcuts import render, redirect, get_object_or_404

from .forms import StudentRegistrationForm, StudentDataForm
from .ml_predictor import PlacementPredictionEngine
from .models import Student, PredictionResult


# Create your views here.

def home(request):
    return render(request, 'placement_app/home.html')


def register_student(request):
    if request.method == 'POST':
        form = StudentRegistrationForm(request.POST)
        if form.is_valid():
            student = form.save()
            request.session['student_id'] = str(student.id)
            messages.success(request, 'Registration successful! Please enter your academic details.')
            return redirect('student_data')
        else:
            form = StudentRegistrationForm()

        return render(request, 'placement/register.html', {'form': form})


def student_data(request):
    student_id = request.session.get('student_id')
    if not student_id:
        messages.error(request, 'Please register first.')
        return redirect('register_student')

    student = get_object_or_404(Student, id=student_id)

    if request.method == 'POST':
        form = StudentDataForm(request.POST)
        if form.is_valid():
            student_data = form.save(commit=False)
            student_data.student = student
            student_data.save()

        #         make predictions
        predictor = PlacementPredictionEngine()
        prediction_result = predictor.preduct(student_data.cgpa, student_data.projects, student_data.certifications,
                                              student_data.internships, student_data.tech_skills_score,
                                              student_data.soft_skills_score, student_data.hackathons)

        #       save predictions result
        prediction = PredictionResult.objects.create(student=student,
                                                     placement_probability=prediction_result['probability']
                                                     , placement_status=prediction_result['status'],
                                                     confidence_status=prediction_result['confidence'],
                                                     rf_prediction=prediction_result['individual_predictions']['rf'],
                                                     xgb_prediction=prediction_result['individual_predictions']['xgb'],
                                                     lgb_prediction=prediction_result['individual_predictions']['lgb'],
                                                     dnn_prediction=prediction_result['individual_predictions']['dnn'])

        request.session['prediction_id']=prediction.id
        return redirect('prediction_result')
    else:
        form=StudentDataForm()

    return render(request,'placement_app/student_data.html',{'form':form,'student':student})

def prediction_result(request):
    prediction_id=request.session.get('prediction_id')
    if not prediction_id:
        messages.error(request,"No prediction found.")
        return redirect('home')

    prediction=get_object_or_404(PredictionResult,id=prediction_id)
    student_data=prediction.student.studentdata

#     get recommendations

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

#     stats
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