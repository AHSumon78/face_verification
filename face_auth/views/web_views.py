import base64
import os
import json
import traceback
import numpy as np
import uuid
import re
from io import BytesIO # মেমরিতে ছবি হ্যান্ডেল করার জন্য
from PIL import Image    # ছবি কনভার্ট করার জন্য
from django.shortcuts import get_object_or_404, render, redirect
from django.http import HttpResponse
from django.views import View
from django.db.models import Q, Count
from django.db.models.functions import TruncDay
from django.contrib.admin.views.decorators import staff_member_required
from django.contrib.auth.decorators import login_required, user_passes_test
from django.utils.decorators import method_decorator
from django.contrib import messages
from django.views.decorators.http import require_POST
from django.core.paginator import Paginator, EmptyPage, PageNotAnInteger
from django.conf import settings
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
from django.utils import timezone
from django.contrib.auth.views import LoginView, LogoutView
from django.urls import reverse_lazy, reverse # ⭐ reverse import করা হয়েছে
from django.db import transaction # অ্যাপ্রুভাল লজিকের জন্য

# লোকাল ইম্পোর্ট (ধরে নিচ্ছি এগুলো একই ডিরেক্টরির বাইরে থেকে আসছে)
from ..models import Person, PhotoUpdateRequest, AccessLog
from ..forms import PersonForm
from .core import verifier, load_embeddings_into_cache
from ..tasks import process_bulk_upload_from_json, recalculate_all_embeddings_task 

# -----------------------------------------------------------
# I. কোর হেল্পার ফাংশন
# -----------------------------------------------------------

def is_superuser(user):
    """Checks if the user is an active superuser."""
    return user.is_active and user.is_superuser

def recalculate_embedding_sync(person_pk):
    """
    Person ID এর ভিত্তিতে এম্বেডিং পুনরায় গণনা করে এবং DB আপডেট করে। 
    """
    try:
        person = Person.objects.get(pk=person_pk)
        if person.photo:
            # নতুন ছবির Path ব্যবহার করে এম্বেডিং গণনা করুন
            new_embedding = verifier.get_embedding_from_path(person.photo.path) 
            
            if new_embedding is not None:
                person.face_embedding = new_embedding.tobytes()
                person.save(update_fields=['face_embedding'])
                return True
            else:
                print(f"ERROR: No face detected in new photo for {person.name} during recalculation.")
                return False
        return False
    except Person.DoesNotExist:
        return False

# -----------------------------------------------------------
# II. ফটো রিকোয়েস্ট অ্যাপ্রুভাল ভিউ
# -----------------------------------------------------------

@staff_member_required
def approve_photo_request(request, request_id, action):
    """
    Handles approval or rejection of a PhotoUpdateRequest by an admin.
    """
    photo_request = get_object_or_404(PhotoUpdateRequest, id=request_id)
    person = photo_request.person

    if photo_request.status != 'PENDING':
        messages.warning(request, f"This request has already been {photo_request.get_status_display()}.")
        # ⭐ সঠিক রিডাইরেক্ট: লিস্ট ভিউতে ফিরে যাওয়া
        return redirect('pending_requests_list') 

    if action == 'approve':
        try:
            # ট্রানজ্যাকশন ব্যবহার করা হলো যাতে কোনো ত্রুটি হলে সবকিছু রোলব্যাক হয়
            with transaction.atomic(): 
                # ১. পুরাতন ছবির পাথ সেভ করুন (Archiving)
                old_photo_name = person.photo.name if person.photo else None
                
                # ২. Person মডেলে নতুন ছবি সেভ করুন (যা পুরানোটিকে রিপ্লেস করবে)
                # প্রথমে নতুন ছবির ফাইলটি সেভ করতে হবে যাতে এটির একটি path থাকে
                # যদি Storage এ নতুন ফাইলটি সেভ না হয়ে থাকে
                if not photo_request.new_photo.closed:
                    photo_request.new_photo.save(photo_request.new_photo.name, photo_request.new_photo.file, save=True)
                
                # Person.photo কে নতুন ফাইল দিয়ে রিপ্লেস করুন
                person.photo.name = photo_request.new_photo.name
                person.save(update_fields=['photo'])

                # ৩. এম্বেডিং আপডেট করুন (Faiss Index-এর জন্য)
                if recalculate_embedding_sync(person.pk):
                    # ৪. সব ঠিক থাকলে রিকোয়েস্ট স্ট্যাটাস আপডেট করুন
                    photo_request.old_photo_path = old_photo_name
                    photo_request.status = 'APPROVED'
                    photo_request.reviewed_at = timezone.now()
                    photo_request.reviewed_by = request.user
                    photo_request.save()
                    messages.success(request, f"Photo updated and embedding recalculated for {person.name}.")
                    
                    # ৫. পুরানো ফিজিক্যাল ফাইলটি ডিলিট করা
                    if old_photo_name and default_storage.exists(old_photo_name):
                         default_storage.delete(old_photo_name)
                    
                    # ক্যাশ রিফ্রেশ
                    load_embeddings_into_cache() 
                else:
                    # যদি ফেস ডিটেক্ট না হয়, ট্রানজ্যাকশন ব্যর্থ হবে
                    messages.error(request, f"Error: Face not detected in the new photo for {person.name}. Action aborted.")
                    # ট্রানজ্যাকশন ব্যর্থ হলে Person.photo টি পরিবর্তন হবে না
                    # কিন্তু আপনাকে অবশ্যই এই ব্যর্থতা রিপোর্ট করতে হবে
                    raise Exception("Face detection failed in new photo.")


        except Exception as e:
            # ট্রানজ্যাকশন স্বয়ংক্রিয়ভাবে রোলব্যাক হবে
            messages.error(request, f"An internal error occurred during approval: {person.name}: {e}")
            traceback.print_exc()
            
    elif action == 'reject':
        # ৬. রিকোয়েস্ট রিজেক্ট করুন
        photo_request.status = 'REJECTED'
        photo_request.reviewed_at = timezone.now()
        photo_request.reviewed_by = request.user
        photo_request.save()
        messages.info(request, f"Photo request for {person.name} rejected.")
        
    else:
        messages.error(request, "Invalid action requested.")

    # ⭐ কাজ শেষ হলে লিস্ট পেজে ফেরত যান ⭐
    return redirect('pending_requests_list')


# -----------------------------------------------------------
# III. স্টাফ-অ্যাসিস্টেড ফটো আপডেট ভিউ
# -----------------------------------------------------------

@login_required
def photo_update_start_view(request):
    # (ফাংশন কোড অপরিবর্তিত)
    context = {
        'page_title': 'Staff Photo Update',
        'student_details': {'found': False}, # ডিফল্ট মান সেট করা হলো
        'student_id_search': '',
    }
    
    if request.method == 'POST':
        student_id = request.POST.get('student_id_input')
        context['student_id_search'] = student_id
        
        if student_id:
            try:
                person = Person.objects.get(student_id=student_id)
                encoded_current_photo = ""
                
                # --- ফাইল পাথ এবং এনকোডিং চেক করুন ---
                if person.photo and os.path.exists(person.photo.path):
                    with open(person.photo.path, "rb") as photo_file:
                        encoded_current_photo = base64.b64encode(photo_file.read()).decode('utf-8')
                
                # ফলাফল কন্ট্যাক্সটে সেভ করা
                context['student_details'] = {
                    'student_id': person.student_id,
                    'name': person.name,
                    'current_photo_b64': encoded_current_photo,
                    'found': True
                }

            except Person.DoesNotExist:
                context['search_error'] = f"Student ID {student_id} not found."
                context['student_details']['found'] = False
            except Exception as e:
                context['search_error'] = f"An internal error occurred: {e}"
                context['student_details']['found'] = False 
                
    return render(request, 'face_auth/photo_update_start.html', context)

@login_required
@require_POST
def process_final_photo_request(request):
    # (ফাংশন কোড অপরিবর্তিত - JPEG কনভার্সন লজিক সহ)
    student_id = request.POST.get('student_id')
    raw_base64_data = request.POST.get('new_photo_base64')

    if not student_id or not raw_base64_data:
        messages.error(request, "Error: Missing student ID or photo data.")
        return redirect('photo_update_start_staff')

    try:
        person = Person.objects.get(student_id=student_id)
        
        # MIME type বিশ্লেষণ এবং base64 ডেটা আলাদা করা
        result = re.match(r'data:image/(.*?);base64,(.*)', raw_base64_data)
        
        if not result:
            messages.error(request, "Error: Invalid photo data format.")
            return redirect('photo_update_start_staff')
            
        base64_data = result.group(2)
        
        # Base64 ডেটা ডিকোড করা
        image_data = base64.b64decode(base64_data)
        
        # ⭐ মূল কনভার্সন লজিক (Pillow ব্যবহার করে) ⭐
        image_stream = BytesIO(image_data)
        image = Image.open(image_stream)
        
        if image.mode in ('RGBA', 'P'):
            image = image.convert('RGB')
        
        output_stream = BytesIO()
        image.save(output_stream, format='JPEG', quality=90) 
        output_stream.seek(0)
        
        file_name = f'{student_id}_{timezone.now().timestamp()}.jpg'
        content_file = ContentFile(output_stream.read(), name=file_name) 
        
        # PhotoUpdateRequest তৈরি করা
        PhotoUpdateRequest.objects.create(
            person=person,
            new_photo=content_file,
            # submitted_by=request.user, 
            status='PENDING'
        )
        
        messages.success(request, "Success! Photo update request submitted (Converted to JPG) for admin review.")
        
    except Person.DoesNotExist:
        messages.error(request, f"Error: Student ID {student_id} not found.")
    except Exception as e:
        messages.error(request, f"An unexpected error occurred during photo processing: {e}")

    return redirect('photo_update_start_staff')

# -----------------------------------------------------------
# IV. পেন্ডিং রিকোয়েস্ট লিস্ট ভিউ (Quick Review)
# -----------------------------------------------------------

@user_passes_test(is_superuser)
def pending_requests_list(request):
    """
    Shows a list of all PENDING photo update requests with old and new photos.
    """
    pending_requests_raw = PhotoUpdateRequest.objects.filter(status='PENDING').select_related('person').order_by('-requested_at')
    
    review_data = []
    # urls.py-তে আপনার এই নাম আছে:
    action_url_name = 'approve_or_reject_photo_request' 
    
    for req in pending_requests_raw:
        old_photo_url = None
        
        # PENDING রিকোয়েস্টের জন্য, Person মডেলে থাকা ছবিটিই হলো 'পুরনো' ছবি।
        if req.person.photo:
             old_photo_url = req.person.photo.url
        
        review_data.append({
            'id': req.pk,
            'name': req.person.name,
            'student_id': req.person.student_id,
            'requested_at': req.requested_at,
            'old_photo_url': old_photo_url,
            'new_photo_url': req.new_photo.url if req.new_photo else None,
            # সরাসরি Approve/Reject লিঙ্কের URL তৈরি করা
            'approve_url': reverse(action_url_name, args=[req.pk, 'approve']),
            'reject_url': reverse(action_url_name, args=[req.pk, 'reject']),
        })
    
    context = {
        'page_title': 'Pending Photo Requests - Quick Review',
        'review_data': review_data, 
    }
    # আপনার দেওয়া টেমপ্লেটের নাম
    return render(request, 'face_auth/review_all_in_one.html', context)


# -----------------------------------------------------------
# V. অন্যান্য অ্যাডমিন ভিউ (CRUD ও ড্যাশবোর্ড)
# -----------------------------------------------------------

@staff_member_required
def home(request):
    # (ফাংশন কোড অপরিবর্তিত)
    today = timezone.now().date()
    total_students = Person.objects.count()
    total_embeddings = Person.objects.filter(face_embedding__isnull=False).count()
    today_access = AccessLog.objects.filter(timestamp__date=today).count()
    pending_photo_requests = PhotoUpdateRequest.objects.filter(status='PENDING').count() 
    
    recent_logs = AccessLog.objects.all().order_by('-timestamp')[:5]
    
    source_data = AccessLog.objects.values('source').annotate(count=Count('source')).order_by('-count')
    source_labels = [item['source'] for item in source_data]
    source_counts = [item['count'] for item in source_data]
    
    seven_days_ago = timezone.now() - timezone.timedelta(days=7)
    access_over_time = (
        AccessLog.objects
        .filter(timestamp__gte=seven_days_ago)
        .annotate(day=TruncDay('timestamp'))
        .values('day')
        .annotate(count=Count('id'))
        .order_by('day')
    )
    
    time_labels = [item['day'].strftime('%b %d') for item in access_over_time]
    time_counts = [item['count'] for item in access_over_time]
    
    top_departments_data = (
        AccessLog.objects
        .exclude(person__department__isnull=True)
        .values('person__department')
        .annotate(count=Count('person__department'))
        .order_by('-count')[:5]
    )
    
    dept_labels = [item['person__department'] for item in top_departments_data]
    dept_counts = [item['count'] for item in top_departments_data]
    
    context = {
        'page_title': 'Dashboard',
        'total_students': total_students,
        'total_embeddings': total_embeddings,
        'today_access': today_access,
        'pending_photo_requests': pending_photo_requests,
        'recent_logs': recent_logs, 
        'chart_source_labels': json.dumps(source_labels),
        'chart_source_counts': json.dumps(source_counts),
        'chart_time_labels': json.dumps(time_labels),
        'chart_time_counts': json.dumps(time_counts),
        'chart_dept_labels': json.dumps(dept_labels),
        'chart_dept_counts': json.dumps(dept_counts),
    }
    
    return render(request, 'face_auth/home.html', context)


@staff_member_required
def student_list_view(request):
    # (ফাংশন কোড অপরিবর্তিত)
    query = request.GET.get('query', '')
    
    if query:
        people_list = Person.objects.filter(
            Q(name__icontains=query) | Q(student_id__icontains=query)
        ).order_by('name')
    else:
        people_list = Person.objects.all().order_by('name')

    paginator = Paginator(people_list, 25)
    page_number = request.GET.get('page')
    
    try:
        page_obj = paginator.get_page(page_number)
    except PageNotAnInteger:
        page_obj = paginator.get_page(1)
    except EmptyPage:
        page_obj = paginator.get_page(paginator.num_pages)

    context = {
        'page_title': 'Student List',
        'page_obj': page_obj,
        'query': query,
    }
    return render(request, 'face_auth/student_list.html', context)

@staff_member_required
def success_view(request):
    # (ফাংশন কোড অপরিবর্তিত)
    return render(request, 'face_auth/success.html')

@login_required
def face_check_view(request):
    # (ফাংশন কোড অপরিবর্তিত)
    return render(request, 'face_auth/face_check.html')

@method_decorator(staff_member_required, name='dispatch')
class AddPersonView(View):
    # (ফাংশন কোড অপরিবর্তিত)
    def get(self, request):
        form = PersonForm()
        return render(request, 'face_auth/add_person.html', {'form': form})
    
    def post(self, request):
        if not verifier:
            return HttpResponse("Face verification service is unavailable.", status=503)
        form = PersonForm(request.POST, request.FILES)
        if form.is_valid():
            person = form.save()
            embedding = verifier.get_embedding_from_path(person.photo.path)
            if embedding is not None:
                person.face_embedding = embedding.astype(np.float32).tobytes()
                person.save(update_fields=['face_embedding'])
                load_embeddings_into_cache() 
                return redirect('success_page')
            else:
                person.delete()
                form.add_error('photo', 'No face was detected in the photo. Please try another one.')
        return render(request, 'face_auth/add_person.html', {'form': form})

@method_decorator(staff_member_required, name='dispatch')
class EditPersonView(View):
    # (ফাংশন কোড অপরিবর্তিত)
    def get(self, request, pk):
        person = get_object_or_404(Person, pk=pk)
        form = PersonForm(instance=person)
        return render(request, 'face_auth/edit_person.html', {'form': form, 'person': person})
    
    def post(self, request, pk):
        if not verifier:
            return HttpResponse("Face verification service is unavailable.", status=503)
        person = get_object_or_404(Person, pk=pk)
        form = PersonForm(request.POST, request.FILES, instance=person)
        if form.is_valid():
            person = form.save()
            if 'photo' in request.FILES:
                embedding = verifier.get_embedding_from_path(person.photo.path)
                if embedding is not None:
                    person.face_embedding = embedding.astype(np.float32).tobytes()
                    person.save(update_fields=['face_embedding'])
                    load_embeddings_into_cache()
                else:
                    form.add_error('photo', 'No face was detected in the new photo.')
                    return render(request, 'face_auth/edit_person.html', {'form': form, 'person': person})
            return redirect('home')
        return render(request, 'face_auth/edit_person.html', {'form': form, 'person': person})

@staff_member_required
@require_POST
def delete_person_view(request, pk):
    # (ফাংশন কোড অপরিবর্তিত)
    try:
        person = get_object_or_404(Person, pk=pk)
        person_name = person.name
        if person.photo:
            person.photo.delete(save=False)
        person.delete()
        print(f"[CACHE] Person {person_name} deleted. Refreshing cache...")
        load_embeddings_into_cache()
        messages.success(request, f"Successfully deleted {person_name} from the database.")
    except Person.DoesNotExist:
        messages.error(request, "Person not found.")
    except Exception as e:
        messages.error(request, f"An error occurred while deleting: {e}")
        traceback.print_exc()
    return redirect('home')

@staff_member_required
def bulk_upload_view(request):
    # (ফাংশন কোড অপরিবর্তিত)
    if request.method == 'POST':
        if 'json_file' not in request.FILES:
            messages.error(request, "No JSON file was selected.")
            return redirect('bulk_upload')
        
        json_file = request.FILES['json_file']

        try:
            file_name = f"bulk_uploads/{json_file.name}_{uuid.uuid4()}.json"
            file_path = default_storage.save(file_name, json_file)
            
            full_path = os.path.join(settings.MEDIA_ROOT, file_path)

            process_bulk_upload_from_json.delay(full_path)
            
            messages.success(request, (
                "File upload successful! Processing has started in the background. "
                "This may take several minutes."
            ))
        
        except Exception as e:
            messages.error(request, f"An error occurred while starting the task: {e}")
            traceback.print_exc()
            
        return redirect('bulk_upload')

    return render(request, 'face_auth/bulk_upload.html')

@staff_member_required
@require_POST
def recalculate_all_embeddings(request):
    # (ফাংশন কোড অপরিবর্তিত)
    print("Recalculate embeddings view called by admin.")
    
    if not verifier:
        messages.error(request, "Face verification service is not available. Cannot start task.")
        return redirect('home')

    try:
        recalculate_all_embeddings_task.delay()
        
        messages.success(request, (
            "Recalculation task started in the background."
            " This may take a very long time. "
            "The cache will be updated automatically upon completion."
        ))
    
    except Exception as e:
        print(f"--- ERROR trying to call recalculate task: {e} ---")
        traceback.print_exc()
        messages.error(request, f"An error occurred while starting the task: {e}")

    return redirect('home')


# -----------------------------------------------------------
# VI. অথেন্টিকেশন ভিউ
# -----------------------------------------------------------

class CustomLoginView(LoginView):
    # (ফাংশন কোড অপরিবর্তিত)
    template_name = 'registration/login.html'
    redirect_authenticated_user = True 

    def get_success_url(self):
        return reverse_lazy('home')

class CustomLogoutView(LogoutView):
    # (ফাংশন কোড অপরিবর্তিত)
    next_page = reverse_lazy('login')