# face_auth/forms.py

from django import forms
from .models import Person

class PersonForm(forms.ModelForm):
    class Meta:
        model = Person
        # ✅ 'age' এবং 'session' সরিয়ে 'student_id' এবং 'designation' যোগ করুন
        fields = [
            'student_id', # নতুন ফিল্ড
            'name', 
            'department', 
            'designation',
             'is_banned', # নতুন ফিল্ড
            'photo'
        ]
        # যদি আপনি চান না যে ফর্ম থেকে student_id দেওয়া হোক, তবে এটি বাদ দিতে পারেন:
        # fields = ['name', 'department', 'designation', 'photo']