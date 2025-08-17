from django import forms
from .models import Student,StudentData

class StudentRegistrationForm(forms.ModelForm):
    class Meta:
        model=Student
        fields=['full_name','enrollment_number','email','contact_number']
        widgets={
            'full_name':forms.TextInput(attrs={'class':'form-control','placeholder':'Enter full name'}),
            'enrollment_numb':forms.TextInput(attrs={'class':'form_control','placeholder':'Enter enrollment number'}),
            'email':forms.EmailInput(attrs={'class':'form-control','placeholder':'Enter email address'}),
            'contact_number':forms.TextInput(attrs={'class':'form-control','placeholder':'Enter contact number'})
        }


class StudentDataForm(forms.ModelForm):
    class Meta:
        model=StudentData
        fields=['cgpa','projects','certifications','internships','tech_skills_score','soft_skills_score','hackathons']

        widgets = {
            'cgpa': forms.NumberInput(attrs={'class': 'form-control', 'min': '0', 'max': '10', 'step': '0.01'}),
            'projects': forms.NumberInput(attrs={'class': 'form-control', 'min': '0'}),
            'certifications': forms.NumberInput(attrs={'class': 'form-control', 'min': '0'}),
            'internships': forms.NumberInput(attrs={'class': 'form-control', 'min': '0'}),
            'tech_skills_score': forms.NumberInput(attrs={'class': 'form-control', 'min': '0', 'max': '100'}),
            'soft_skills_score': forms.NumberInput(attrs={'class': 'form-control', 'min': '0', 'max': '100'}),
            'hackathons': forms.NumberInput(attrs={'class': 'form-control', 'min': '0'}),
        }