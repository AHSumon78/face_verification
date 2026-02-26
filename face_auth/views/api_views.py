import base64
import io
import json
import os
import numpy as np
import traceback 
from PIL import Image
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.contrib.auth import authenticate
from django.core.files.base import ContentFile
from django.utils import timezone 

# Channels ইম্পোর্টস 
from asgiref.sync import async_to_sync
from channels.layers import get_channel_layer

# DRF ইম্পোর্টস
from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import IsAuthenticated
from rest_framework.authtoken.models import Token 

# লোকাল ইম্পোর্টস
from .core import verifier, CACHED_PERSONS, FAISS_INDEX
from ..models import Person, AccessLog, FailedAttemptLog, PhotoUpdateRequest
from face_auth.detection_logic import check_for_suspicious_activity

# --- ফাংশন: WebSocket অ্যালার্ট পুশ করা ---
def push_alert_to_dashboard(alert_data):
    """Sends real-time alert via Django Channels to the 'admin_alerts' group."""
    
    # Channel Layer পান
    channel_layer = get_channel_layer()
    group_name = 'admin_alerts'

    # সিনক্রোনাস ভিউ থেকে অ্যাসিনক্রোনাস Channel Layer ফাংশন কল করা
    async_to_sync(channel_layer.group_send)(
        group_name,
        {
            'type': 'send.alert', 
            'data': alert_data, 
        }
    )
# --- ফাংশন: WebSocket অ্যালার্ট পুশ করা (সংশোধিত শেষ) ---


def decode_base64_file(data, name='unrecognized_face.jpg'):
    """Decodes base64 string and returns a ContentFile."""
    try:
        if ';base64,' in data:
            format, imgstr = data.split(';base64,')
        else:
            imgstr = data 

        data = ContentFile(base64.b64decode(imgstr), name=name)
        return data
    except Exception as e:
        print(f"Error decoding base64: {e}")
        return None

# -----------------------------------------------------------
# API Endpoints
# -----------------------------------------------------------

@api_view(['POST'])
@permission_classes([IsAuthenticated])
def check_face_endpoint(request):
    """
    ওয়েব পেজ (FormData) থেকে আপলোড করা ছবি গ্রহণ করে এবং ফেস ম্যাচিং করে।
    লগইন করা স্টাফের ইউজারনেম Source হিসেবে সেভ হবে।
    """
    if not verifier:
        return JsonResponse({'status': 'error', 'message': 'Face verification service is not available.'}, status=503)
    
    # লগইন করা স্টাফ/অপারেটরকে সোর্স হিসেবে নিন
    staff_source = f"Web Staff: {request.user.username}"
    
    if 'image' not in request.FILES:
        return JsonResponse({'status': 'error', 'message': 'No image provided.'}, status=400)
    
    uploaded_file = request.FILES['image']
    
    try:
        # --- ছবি প্রসেসিং ---
        image = Image.open(io.BytesIO(uploaded_file.read())).convert('RGB')
        uploaded_image_pixels = np.asarray(image)
        uploaded_embedding = verifier.get_embedding_from_pixels(uploaded_image_pixels)
        
        if uploaded_embedding is None:
            return JsonResponse({'status': 'error', 'message': 'No face detected in the uploaded image.'}, status=400)
        
        # --- Faiss সার্চ লজিক ---
        if FAISS_INDEX is None or not CACHED_PERSONS:
            return JsonResponse({'status': 'error', 'message': 'Face index is not ready or no faces are registered.'}, status=500)

        query_vector = np.array([uploaded_embedding]).astype('float32')
        D, I = FAISS_INDEX.search(query_vector, k=1)
        min_distance_index = I[0][0]
        min_distance_squared = D[0][0]
        min_distance = np.sqrt(min_distance_squared)

        # ৪. থ্রেশহোল্ডের সাথে তুলনা করুন
        if min_distance < verifier.threshold:
            matched_person = CACHED_PERSONS[min_distance_index]
            
            # ✅ SUCCESS LOGGING: স্টাফের ইউজারনেম সেভ হবে
            new_log = AccessLog.objects.create(person=matched_person, is_success=True, source=staff_source)
            
            # ⭐ ইন্টিগ্রেশন A: সফল লগ-এর পরে BANNED স্ট্যাটাস চেক করুন ⭐
            alert_data = check_for_suspicious_activity(new_log)
            if alert_data:
                push_alert_to_dashboard(alert_data)
            
            try:
                with open(matched_person.photo.path, "rb") as image_file:
                    encoded_photo = base64.b64encode(image_file.read()).decode('utf-8')
            except Exception:
                encoded_photo = ""
            
            # ⭐ BANNED STATUS যুক্ত করা হলো ⭐
            return JsonResponse({
                'status': 'success',
                'message': f'Match found for {matched_person.name}. Distance: {min_distance:.4f}',
                'subject_details': {
                    'student_id': matched_person.student_id,
                    'name': matched_person.name,
                    'department': matched_person.department,
                    'designation': matched_person.designation,
                    'photo': encoded_photo,
                    'banned_status': matched_person.is_banned if hasattr(matched_person, 'is_banned') else False # ধরে নিলাম Person মডেলে is_banned আছে
                }
            })
        else:
            # ❌ FAILURE LOGGING: স্টাফের ইউজারনেম এবং ছবি সেভ হবে
            file_name = f'web_unrecognized_{timezone.now().strftime("%Y%m%d%H%M%S")}.jpg'
            uploaded_file.seek(0)
            new_log = AccessLog.objects.create(
                is_success=False,
                source=staff_source,
                # Note: We save the image separately in FailedAttemptLog for convenience 
                # but log the attempt in AccessLog for spike detection.
            )
            
            FailedAttemptLog.objects.create(
                captured_photo=ContentFile(uploaded_file.read(), name=file_name), 
                source=staff_source,
            )
            
            # ⭐ ইন্টিগ্রেশন B: ব্যর্থ লগ-এর পরে SPIKE স্ট্যাটাস চেক করুন ⭐
            alert_data = check_for_suspicious_activity(new_log)
            if alert_data:
                push_alert_to_dashboard(alert_data)
            
            return JsonResponse({'status': 'error', 'message': f'No matching face found. Closest distance was {min_distance:.4f}'}, status=404)
    
    except Exception as e:
        traceback.print_exc()
        return JsonResponse({'status': 'error', 'message': f'An internal server error occurred: {e}'}, status=500)


@api_view(['POST'])
@permission_classes([IsAuthenticated])
def detect_face_endpoint(request):
    """
    Flutter অ্যাপ (JSON Base64) থেকে ছবি গ্রহণ করে এবং ফেস ম্যাচিং করে।
    লগইন করা স্টাফের ইউজারনেম Source হিসেবে সেভ হবে।
    """
    if not verifier:
        return JsonResponse({'status': 'error', 'message': 'Face verification service is not available.'}, status=503)
    
    # লগইন করা স্টাফ/অপারেটরকে সোর্স হিসেবে নিন
    staff_source = f"App Staff: {request.user.username}"
    
    try:
        # --- ছবি প্রসেসিং ---
        data = json.loads(request.body)
        image_b64 = data.get('image')
        
        if not image_b64:
            return JsonResponse({'status': 'error', 'message': 'No image data provided.'}, status=400)

        image_data = base64.b64decode(image_b64)
        image = Image.open(io.BytesIO(image_data)).convert('RGB')
        uploaded_image_pixels = np.asarray(image)
        uploaded_embedding = verifier.get_embedding_from_pixels(uploaded_image_pixels)
        
        if uploaded_embedding is None:
            return JsonResponse({'status': 'error', 'message': 'No face detected in the uploaded image.'}, status=400)

        # --- Faiss সার্চ লজিক ---
        if FAISS_INDEX is None or not CACHED_PERSONS:
            return JsonResponse({'status': 'error', 'message': 'Face index is not ready or no faces are registered.'}, status=500)

        query_vector = np.array([uploaded_embedding]).astype('float32')
        D, I = FAISS_INDEX.search(query_vector, k=1)
        min_distance_index = I[0][0]
        min_distance_squared = D[0][0]
        min_distance = np.sqrt(min_distance_squared)

        # ৪. থ্রেশহোল্ডের সাথে তুলনা করুন
        if min_distance < verifier.threshold:
            matched_person = CACHED_PERSONS[min_distance_index]
            
            # ✅ SUCCESS LOGGING: স্টাফের ইউজারনেম সেভ হবে
            new_log = AccessLog.objects.create(person=matched_person, is_success=True, source=staff_source)
            
            # ⭐ ইন্টিগ্রেশন A: সফল লগ-এর পরে BANNED স্ট্যাটাস চেক করুন ⭐
            alert_data = check_for_suspicious_activity(new_log)
            if alert_data:
                push_alert_to_dashboard(alert_data)
            
            try:
                with open(matched_person.photo.path, "rb") as image_file:
                    encoded_photo = base64.b64encode(image_file.read()).decode('utf-8')
            except Exception:
                encoded_photo = ""
            
            # ⭐ BANNED STATUS যুক্ত করা হলো ⭐
            return JsonResponse({
                'status': 'success', 
                'message': 'Face detected and matched.',
                'subject_details': { 
                    'student_id': matched_person.student_id,
                    'name': matched_person.name, 
                    'department': matched_person.department, 
                    'designation': matched_person.designation,
                    'photo': encoded_photo,
                    'banned_status': matched_person.is_banned if hasattr(matched_person, 'is_banned') else False # ধরে নিলাম Person মডেলে is_banned আছে
                }
            })
        else:
            # ❌ FAILURE LOGGING: স্টাফের ইউজারনেম এবং ছবি সেভ হবে
            if image_b64:
                file_name = f'app_unrecognized_{timezone.now().strftime("%Y%m%d%H%M%S")}.jpg'
                image_file = decode_base64_file(image_b64, name=file_name)

                new_log = AccessLog.objects.create(
                    is_success=False,
                    source=staff_source,
                )
                
                if image_file:
                    FailedAttemptLog.objects.create(
                        captured_photo=image_file,
                        source=staff_source,
                    )
                
                # ⭐ ইন্টিগ্রেশন B: ব্যর্থ লগ-এর পরে SPIKE স্ট্যাটাস চেক করুন ⭐
                alert_data = check_for_suspicious_activity(new_log)
                if alert_data:
                    push_alert_to_dashboard(alert_data)
            return JsonResponse({'status': 'error', 'message': 'No matching face found in the database'}, status=404)
    
    except Exception as e:
        traceback.print_exc()
        return JsonResponse({'status': 'error', 'message': f'An internal server error occurred: {e}'}, status=500)


@csrf_exempt
def flutter_login(request):
# ... (এই ফাংশনটি অপরিবর্তিত) ...
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            username = data.get('username')
            password = data.get('password')

            user = authenticate(request, username=username, password=password)

            if user is not None:
                token, created = Token.objects.get_or_create(user=user)
                return JsonResponse({'status': 'success', 'token': token.key})
            else:
                return JsonResponse({'status': 'error', 'message': 'Invalid credentials'}, status=401)
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
            
    return JsonResponse({'status': 'error', 'message': 'Only POST requests are allowed'}, status=405)


@api_view(['POST'])
@permission_classes([IsAuthenticated])
def staff_assisted_photo_update(request):
# ... (এই ফাংশনটি অপরিবর্তিত) ...
    staff_source = f"Staff: {request.user.username}" 
    
    try:
        data = json.loads(request.body)
        student_id = data.get('student_id')
        image_b64 = data.get('image')

        # ১. প্রয়োজনীয় ইনপুট যাচাই
        if not student_id or not image_b64:
            return JsonResponse({'status': 'error', 'message': 'Student ID and new image data are required.'}, status=400)

        # ২. টার্গেট ছাত্রকে চিহ্নিত করা
        try:
            person = Person.objects.get(student_id=student_id)
        except Person.DoesNotExist:
            return JsonResponse({'status': 'error', 'message': f'Student ID {student_id} not found.'}, status=404)

        # ৩. ছবি decode এবং validation
        file_name = f'staff_update_{student_id}_{timezone.now().strftime("%Y%m%d%H%M%S")}.jpg'
        image_file = decode_base64_file(image_b64, name=file_name)

        if not image_file:
            return JsonResponse({'status': 'error', 'message': 'Invalid image format or data.'}, status=400)

        # ৪. PhotoUpdateRequest তৈরি করা (অপেক্ষা করা হচ্ছে অ্যাডমিন Verifiction-এর জন্য)
        PhotoUpdateRequest.objects.create(
            person=person,
            new_photo=image_file,
            submitted_by_info=staff_source 
        )
        
        # ৫. রেসপন্সে ছাত্রের বর্তমান ছবি এবং নাম দেখানো (Client-কে প্রিভিউ দেওয়ার জন্য)
        # বর্তমান ছবিটি Base64 এ encode করা হলো
        try:
            with open(person.photo.path, "rb") as photo_file:
                encoded_current_photo = base64.b64encode(photo_file.read()).decode('utf-8')
        except Exception:
            encoded_current_photo = ""

        return JsonResponse({
            'status': 'success', 
            'message': f'Photo update request submitted for {person.name} by {request.user.username}. Waiting for Admin review.',
            'target_details': {
                'name': person.name,
                'student_id': person.student_id,
                'current_photo_b64': encoded_current_photo 
            }
        }, status=201)

    except json.JSONDecodeError:
        return JsonResponse({'status': 'error', 'message': 'Invalid JSON format.'}, status=400)
    except Exception as e:
        traceback.print_exc()
        return JsonResponse({'status': 'error', 'message': f'Internal Server Error: {e}'}, status=500)


@api_view(['GET'])
@permission_classes([IsAuthenticated])
def get_student_info(request):
# ... (এই ফাংশনটি অপরিবর্তিত) ...
    student_id = request.GET.get('student_id')
    
    if not student_id:
        return JsonResponse({'status': 'error', 'message': 'Student ID is required.'}, status=400)

    try:
        person = Person.objects.get(student_id=student_id)
    except Person.DoesNotExist:
        return JsonResponse({'status': 'error', 'message': f'Student ID {student_id} not found.'}, status=404)

    encoded_current_photo = ""
    if person.photo and os.path.exists(person.photo.path):
        try:
            with open(person.photo.path, "rb") as photo_file:
                encoded_current_photo = base64.b64encode(photo_file.read()).decode('utf-8')
        except Exception:
            pass

    return JsonResponse({
        'status': 'success', 
        'message': 'Student information retrieved.',
        'student_details': {
            'student_id': person.student_id,
            'name': person.name,
            'current_photo_b64': encoded_current_photo 
        }
    }, status=200)