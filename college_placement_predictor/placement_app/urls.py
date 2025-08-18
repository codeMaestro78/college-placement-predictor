from django.urls import path
from . import views

urlpatterns=[
    path('',views.home,name='home'),
    path('register/',views.register_student,name='register_student'),
    path('data/',views.student_data,name='student_data'),
    path('result/',views.prediction_result,name='prediction_result'),
    path('admin-dashboard/',views.admin_dashboard,name='admin_dashboard')
]