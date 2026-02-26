# face_auth/models.py

from django.db import models
from django.contrib.auth.models import User

# এই ফাংশনটি ফাইল নেমিং কনভেনশন নিশ্চিত করবে
def face_directory_path(instance, filename):
    # এটি student_id ব্যবহার করে 'faces/2110176118.jpg' তৈরি করবে
    return f'faces/{instance.student_id}.jpg'

class Person(models.Model):
    # 'cardId' থেকে ম্যাপ করা হয়েছে
    student_id = models.CharField(max_length=50, unique=True, primary_key=True)
    name = models.CharField(max_length=255)
    department = models.CharField(max_length=255)
    designation = models.CharField(max_length=255, default='UNSPECIFIED')    
    is_banned = models.BooleanField(default=False, verbose_name="Banned Status") 
    # ✅ কাস্টম upload_to ফাংশন ব্যবহার করা হয়েছে
    photo = models.ImageField(upload_to=face_directory_path) 
    
    face_embedding = models.BinaryField(null=True, blank=True) 

    def __str__(self):
        return f"{self.name} ({self.student_id})"
    
    class Meta:
        verbose_name = "Registered Person"
        verbose_name_plural = "Registered Persons"


class AccessLog(models.Model):
    """
    প্রতিটি সফল/ব্যর্থ ফেস ম্যাচিং-এর লগ সংরক্ষণ করে।
    """
    person = models.ForeignKey(
        Person, 
        on_delete=models.SET_NULL, # যদি ছাত্র ডিলিটও হয়ে যায়, লগ যেন থাকে
        null=True, 
        blank=True
    )
    is_success = models.BooleanField(default=False, verbose_name="Access Granted") # সফল না ব্যর্থ?
    timestamp = models.DateTimeField(
        auto_now_add=True # স্বয়ংক্রিয়ভাবে বর্তমান সময় সেভ করবে
    )
    source = models.CharField(
        max_length=100, 
        help_text="e.g., 'Web Staff: username', 'Flutter App API'"
    )

    def __str__(self):
        person_name = self.person.name if self.person else "Unrecognized Attempt"
        status = "SUCCESS" if self.is_success else "FAILED"
        time_str = self.timestamp.strftime('%d %b %Y %I:%M %p')
        return f"[{status}] {person_name} at {time_str} from {self.source}"

    class Meta:
        ordering = ['-timestamp'] # লগগুলো নতুন থেকে পুরনোর দিকে সাজাবে
        verbose_name = "Access Log"
        verbose_name_plural = "Access Logs"


class FailedAttemptLog(models.Model):
    """
    Logs attempts where a face was detected but no matching Person 
    was found within the acceptable threshold (unrecognized person).
    """
    # ছবিটি সেভ করার জন্য, যাতে অ্যাডমিন দেখতে পারেন কে ঢোকার চেষ্টা করেছিল
    captured_photo = models.ImageField(upload_to='unrecognized_faces/') 
    
    # কখন এই ঘটনাটি ঘটেছে
    timestamp = models.DateTimeField(auto_now_add=True)
    
    # কোন সোর্স থেকে ফেস এসেছে (যেমন: Flutter App, Web Camera, etc.)
    source = models.CharField(max_length=50, default='Unknown')
    
    def __str__(self):
        return f"Unrecognized face from {self.source} at {self.timestamp.strftime('%Y-%m-%d %H:%M:%S')}"

    class Meta:
        verbose_name = "Failed Attempt Log"
        verbose_name_plural = "Failed Attempt Logs"
        ordering = ['-timestamp']

# Constants for Request Status
STATUS_CHOICES = [
    ('PENDING', 'Pending Review'),
    ('APPROVED', 'Approved & Replaced'),
    ('REJECTED', 'Rejected'),
]

class PhotoUpdateRequest(models.Model):
    """
    Holds a photo submitted for admin review to update a Person's photo.
    """
    
    # কোন Person-এর জন্য এই রিকোয়েস্ট
    person = models.ForeignKey('Person', on_delete=models.CASCADE, related_name='photo_updates')
    
    # স্টাফ বা অ্যাপ দ্বারা পাঠানো নতুন ছবিটি
    new_photo = models.ImageField(upload_to='new_photo_requests/') 
    
    # কে রিকোয়েস্ট করেছেন (ইউজারনেম বা আইডি)
    # আপনি API ভিউতে submitted_by_info সেভ করেছেন, তাই এটি CharField হিসেবে রাখাই ভালো।
    submitted_by = models.ForeignKey(
        User, 
        on_delete=models.SET_NULL, 
        null=True, 
        blank=True, 
        related_name='photo_requests_submitted', # related_name পরিবর্তন করা হলো
        verbose_name="Request Submitted By"
    )
    
    # রিকোয়েস্টের সময় 
    requested_at = models.DateTimeField(auto_now_add=True)
    
    # রিকোয়েস্টের বর্তমান অবস্থা
    status = models.CharField(max_length=10, choices=STATUS_CHOICES, default='PENDING')
    
    # যখন রিভিউ করা হয়েছে
    reviewed_at = models.DateTimeField(null=True, blank=True)
    
    # পূর্বের ছবির পাথ (Archiving) 
    old_photo_path = models.CharField(max_length=255, null=True, blank=True) 
    
    # অ্যাডমিন নোটস
    admin_notes = models.TextField(
        null=True, 
        blank=True, 
        verbose_name="Admin Notes / Reason for Rejection"
    )

    def __str__(self):
        return f"Photo update for {self.person.name} ({self.status})"

    class Meta:
        verbose_name = "Photo Update Request"
        verbose_name_plural = "Photo Update Requests"
        ordering = ['-requested_at']