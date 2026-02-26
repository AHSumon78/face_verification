from django.contrib import admin
from django.utils.html import format_html # HTML ফরম্যাটিং এর জন্য
from django.urls import reverse # কাস্টম URL তৈরির জন্য
from django.db import transaction # অ্যাপ্রুভাল লজিক নিরাপদ করতে
from django.contrib import messages # মেসেজ দেখানোর জন্য
from django.utils import timezone # টাইমজোনের জন্য
import os # ফাইল ডিলিট করার জন্য
from django.contrib import admin
from django.shortcuts import render, redirect
from django.urls import path

# মনে রাখবেন, এই ইম্পোর্টগুলো আপনার প্রোজেক্টের কাঠামোর উপর নির্ভর করবে
from .models import Person, AccessLog, FailedAttemptLog, PhotoUpdateRequest 
from .views.web_views import recalculate_embedding_sync # <<<--- web_views থেকে কোর লজিক ইম্পোর্ট
from django.core.files.storage import default_storage # ফাইল ডিলিট করার জন্য

# Person এবং AccessLog মডেলগুলো আগে থেকেই রেজিস্টার করা থাকতে পারে

# FailedAttemptLog-এর জন্য অ্যাডমিন ক্লাস
@admin.register(FailedAttemptLog)
class FailedAttemptLogAdmin(admin.ModelAdmin):
    list_display = ('timestamp', 'source', 'preview_photo')
    list_filter = ('source',)
    readonly_fields = ('timestamp', 'captured_photo', 'source')
    search_fields = ('source',)

    def preview_photo(self, obj):
        # অ্যাডমিন প্যানেলে ছবির ছোট প্রিভিউ দেখানোর জন্য
        if obj.captured_photo:
            return format_html('<img src="{}" style="width: 50px; height: 50px; object-fit: cover; border-radius: 5px;" />', obj.captured_photo.url)
        return "No Photo"
    preview_photo.short_description = 'Photo'


# PhotoUpdateRequest-এর জন্য অ্যাডমিন ক্লাস (সংশোধিত)
@admin.register(PhotoUpdateRequest)
class PhotoUpdateRequestAdmin(admin.ModelAdmin):
    # এখানে 'actions' বাদ দেওয়া হলো, কারণ আমরা কাস্টম পেজ থেকে Approve/Reject করব
    list_display = ('person_name', 'submitted_by', 'status', 'requested_at')
    list_filter = ('status',)
    search_fields = ('person__student_id', 'person__name')
    readonly_fields = ('person', 'submitted_by', 'new_photo') # ডিফল্ট এডিট ফর্মে

    @admin.display(description='Person Name')
    def person_name(self, obj):
        return obj.person.name
    
    # ⭐ নতুন URL প্যাটার্ন যোগ করুন ⭐
    def get_urls(self):
        urls = super().get_urls()
        custom_urls = [
            path('<int:request_id>/review/', self.admin_site.admin_view(self.review_view), name='photoupdaterequest_review'),
            path('<int:request_id>/approve/', self.admin_site.admin_view(self.process_request), {'action': 'approve'}, name='photoupdaterequest_approve'),
            path('<int:request_id>/reject/', self.admin_site.admin_view(self.process_request), {'action': 'reject'}, name='photoupdaterequest_reject'),
        ]
        return custom_urls + urls

    # ⭐ কাস্টম রিভিউ ভিউ ফাংশন ⭐
    def review_view(self, request, request_id, extra_context=None):
        request_obj = PhotoUpdateRequest.objects.get(pk=request_id)
        
        context = self.admin_site.each_context(request)
        context.update({
            'title': 'Review Photo Update Request',
            'request_obj': request_obj,
            'person_obj': request_obj.person,
            'has_permission': True,
            'opts': self.model._meta, # টেমপ্লেটকে মডেলে অ্যাক্সেস দিতে
        })
        # 'admin/photoupdaterequest/review.html' টেমপ্লেট লোড হবে
        return render(request, 'admin/photoupdaterequest/review.html', context)

    # ⭐ কাস্টম Approve/Reject প্রসেস ভিউ ফাংশন ⭐
    @transaction.atomic
    def process_request(self, request, request_id, action):
        request_obj = PhotoUpdateRequest.objects.get(pk=request_id)

        if request_obj.status != 'PENDING':
            messages.warning(request, f"Request is already {request_obj.status}.")
            return redirect('admin:face_auth_photoupdaterequest_changelist')
            
        if action == 'approve':
            person = request_obj.person
            # ১. নতুন ছবিটিকে Person মডেলে সেভ করুন
            if request_obj.new_photo:
                person.photo.save(
                    request_obj.new_photo.name,
                    request_obj.new_photo.file,
                    save=False
                )
                recalculate_embedding_sync(person) 
                person.save() 
            
            # ২. অনুরোধের স্ট্যাটাস আপডেট করা
            request_obj.status = 'APPROVED'
            request_obj.save()
            messages.success(request, f"Photo update request for {person.name} approved.")

        elif action == 'reject':
            request_obj.status = 'REJECTED'
            request_obj.save()
            messages.warning(request, f"Photo update request for {request_obj.person.name} rejected.")
            
        # কাজটি শেষ হওয়ার পর মেইন লিস্টে ফেরত যাওয়া
        return redirect('admin:face_auth_photoupdaterequest_changelist')

@admin.register(Person)
class PersonAdmin(admin.ModelAdmin):
    list_display = ('name', 'student_id', 'department', 'designation')
    search_fields = ('name', 'student_id', 'department')
    list_filter = ('department', 'designation')

@admin.register(AccessLog)
class AccessLogAdmin(admin.ModelAdmin):
    list_display = ('person', 'timestamp', 'source')
    list_filter = ('source', 'timestamp')
    search_fields = ('person__name', 'person__student_id')
    
    # লগগুলো শুধু দেখার জন্য
    def has_add_permission(self, request):
        return False
    def has_change_permission(self, request, obj=None):
        return False
    def has_delete_permission(self, request, obj=None):
        return False