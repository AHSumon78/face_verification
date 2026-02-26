from django.shortcuts import get_object_or_404, render, redirect
from django.http import HttpResponse, JsonResponse
from django.views import View
from .forms import PersonForm
from .models import Person
from django.conf import settings
import os
from .face_verifier import FaceVerifier
import numpy as np
import base64
import io
from PIL import Image
import traceback
import json



# --- নিরাপত্তা এবং অন্যান্য প্রয়োজনীয় ইম্পোর্ট ---
from django.db.models import Q
from django.contrib.admin.views.decorators import staff_member_required
from django.contrib.auth.decorators import login_required
from django.utils.decorators import method_decorator
from django.views.decorators.csrf import csrf_exempt
from django.contrib.auth import authenticate
from rest_framework.authtoken.models import Token
from django.core.paginator import Paginator
from django.core.files.base import ContentFile  # <-- নতুন ইম্পোর্ট
from django.contrib import messages
from django.views.decorators.http import require_POST


# --- ইন-মেমোরি ক্যাশিং ---
CACHED_EMBEDDINGS = None
CACHED_PERSONS = None
# --- face_auth/views.py এর শেষে এই দুটি লাইন যোগ করুন ---
# global variable, যা AppConfig থেকে ইনিশিয়ালাইজ করা হবে।
verifier = None 
#load_embeddings_into_cache() # ফাংশনটি ডিফাইন করা থাকুক
# --------------------------------------------------------
def load_embeddings_into_cache():
    """
    ডাটাবেস থেকে সমস্ত embedding লোড করে এবং গ্লোবাল ভেরিয়েবলে ক্যাশ করে।
    """
    global CACHED_EMBEDDINGS, CACHED_PERSONS
    print("\n[CACHE] Refreshing embeddings cache from database...")
    
    people_with_embeddings = Person.objects.filter(face_embedding__isnull=False).order_by('student_id')
    
    if not people_with_embeddings.exists():
        print("[CACHE] No embeddings found. Cache is empty.")
        CACHED_EMBEDDINGS = np.array([])
        CACHED_PERSONS = []
        return

    stored_embeddings = []
    persons_list = []
    for person in people_with_embeddings:
        # DB থেকে বাইটস্ হিসাবে আসা embedding-কে np.float32 array-তে রূপান্তর
        stored_embeddings.append(np.frombuffer(person.face_embedding, dtype=np.float32))
        persons_list.append(person)

    CACHED_EMBEDDINGS = np.array(stored_embeddings)
    CACHED_PERSONS = persons_list
    print(f"[CACHE] Successfully loaded and cached {len(CACHED_PERSONS)} embeddings into memory.\n")

try:
    # FaceVerifier ইনিশিয়ালাইজ করার সময় ক্যাশ লোড করা
    verifier = FaceVerifier(threshold=1.15)
    load_embeddings_into_cache()
except Exception as e:
    print(f"--- CRITICAL ERROR: Could not initialize FaceVerifier or Cache: {e} ---")
    verifier = None
    
# শুধুমাত্র নিশ্চিত করার জন্য পুনরায় কল করা
load_embeddings_into_cache()


# --- ওয়েব ইন্টারফেসের জন্য ভিউ ---
@staff_member_required
def home(request):
    # URL থেকে 'query' প্যারামিটার নিন
    query = request.GET.get('query')
    
    # সব Person অবজেক্ট fetch করার জন্য প্রাথমিক queryset
    all_people = Person.objects.all()

    if query:
        # যদি কোনো query থাকে, তবে Student ID অথবা Name দিয়ে ফিল্টার করুন
        # Q-object ব্যবহার করে OR লজিক তৈরি করা হয়েছে
        all_people = all_people.filter(
            Q(student_id__icontains=query) | # Student ID ফিল্ডে সার্চ
            Q(name__icontains=query)        # Name ফিল্ডে সার্চ
        )
        
    # Student ID অনুযায়ী ডেটা সর্ট করুন
    all_people = all_people.order_by('student_id')
    
    # প্রতি পেজে ৫০টি আইটেম সেট করা হলো
    paginator = Paginator(all_people, 50)  
    
    # URL থেকে বর্তমান পেজ নম্বর নিন
    page_number = request.GET.get('page')
    
    # সেই পেজের আইটেমগুলি Page Object হিসেবে নিন
    page_obj = paginator.get_page(page_number)
    
    context = {
        'page_obj': page_obj, 
        'query': query or '' # সার্চ ইনপুট বক্সে query টি ধরে রাখার জন্য এটি পাঠানো হলো
    }
    return render(request, 'face_auth/home.html', context)

@staff_member_required
def success_view(request):
    return render(request, 'face_auth/success.html')

# --- ফেস ডিটেকশন এন্ডপয়েন্ট (সংশোধিত: হার্ডকোড সরিয়ে আসল লজিক যুক্ত করা হলো) ---
@login_required
def face_check_view(request):
    """Renders the face detection page for capturing/uploading images."""
    return render(request, 'face_auth/face_check.html')


@csrf_exempt
def check_face_endpoint(request):
    """
    ওয়েব পেজ (FormData) থেকে আপলোড করা ছবি গ্রহণ করে এবং ফেস ম্যাচিং করে।
    এটি CACHED_EMBEDDINGS এবং verifier ব্যবহার করে।
    """
    global verifier, CACHED_EMBEDDINGS, CACHED_PERSONS
    
    if request.method == 'POST':
        # ১. verifier সার্ভিস চেক
        if not verifier:
            return JsonResponse({'status': 'error', 'message': 'Face verification service is not available.'}, status=503)

        # ২. ইমেজ ফাইল চেক
        if 'image' not in request.FILES:
            return JsonResponse({'status': 'error', 'message': 'No image provided.'}, status=400)
        
        uploaded_file = request.FILES['image']
        
        try:
            # ৩. ফাইলটিকে PIL Image এবং তারপর NumPy array-তে রূপান্তর
            # Django-র File object থেকে .read() করে io.BytesIO-তে পাঠানো
            image = Image.open(io.BytesIO(uploaded_file.read())).convert('RGB')
            uploaded_image_pixels = np.asarray(image)
            
            # ৪. ফেস এনকোডিং বের করুন
            uploaded_embedding = verifier.get_embedding_from_pixels(uploaded_image_pixels)
            
            if uploaded_embedding is None:
                print("[DEBUG] No face was detected by the verifier (Web Upload).")
                return JsonResponse({'status': 'error', 'message': 'No face detected in the uploaded image.'}, status=400)
            
            # ৫. ক্যাশ চেক ও ম্যাচিং শুরু
            if CACHED_EMBEDDINGS is None or len(CACHED_EMBEDDINGS) == 0:
                print("[DEBUG] No embeddings found in the cache.")
                return JsonResponse({'status': 'error', 'message': 'No faces registered in the database.'}, status=404)

            # দূরত্ব নির্ণয়
            distances = np.linalg.norm(CACHED_EMBEDDINGS - uploaded_embedding, axis=1)
            
            min_distance_index = np.argmin(distances)
            min_distance = distances[min_distance_index]
            
            print(f"[DEBUG] Closest match found with distance: {min_distance:.4f}")

            # ৬. থ্রেশহোল্ডের সাথে তুলনা
            if min_distance < verifier.threshold:
                matched_person = CACHED_PERSONS[min_distance_index]
                print(f"[DEBUG] Match found: {matched_person.name}")
                
                # ছবির পথ থেকে Base64 এনকোড করা
                try:
                    with open(matched_person.photo.path, "rb") as image_file:
                        encoded_photo = base64.b64encode(image_file.read()).decode('utf-8')
                except FileNotFoundError:
                    # যদি ছবি না পাওয়া যায়
                    encoded_photo = "" # Base64 খালি রাখুন বা একটি ডিফল্ট ব্যবহার করুন
                
                # সফল JSON রেসপন্স
                return JsonResponse({
                    'status': 'success',
                    'message': f'Match found for {matched_person.name}. Distance: {min_distance:.4f}',
                    'subject_details': {
                        'student_id': matched_person.student_id,
                        'name': matched_person.name,
                        'department': matched_person.department,
                        'designation': matched_person.designation,
                        'photo': encoded_photo
                    }
                })
            
            # ৭. কোনো ম্যাচ পাওয়া না গেলে
            print("[DEBUG] No match found meeting the threshold.")
            return JsonResponse({'status': 'error', 'message': f'No matching face found in the database. Closest distance was {min_distance:.4f}'}, status=404)
        
        except Exception:
            print("\n--- [DEBUG] AN UNEXPECTED ERROR OCCURRED during file processing/matching ---")
            traceback.print_exc()
            print("------------------------------------------------------------------------\n")
            return JsonResponse({'status': 'error', 'message': 'An internal server error occurred during face processing.'}, status=500)

    return JsonResponse({'status': 'error', 'message': 'Invalid request method.'}, status=405)


@csrf_exempt
def detect_face_endpoint(request):
    # এই ফাংশনটি JSON Base64-এর জন্য তৈরি, এটি অপরিবর্তিত রাখা হলো।
    if request.method == 'POST':
        if not verifier:
            return JsonResponse({'status': 'error', 'message': 'Face verification service is not available.'}, status=503)
        
        print("\n[DEBUG] Received request for face detection.")
        
        try:
            data = json.loads(request.body)
            image_b64 = data.get('image')
            if not image_b64:
                print("[DEBUG] Error: No image data in request.")
                return JsonResponse({'status': 'error', 'message': 'No image data provided.'}, status=400)

            print("[DEBUG] Decoding base64 image...")
            image_data = base64.b64decode(image_b64)

            image = Image.open(io.BytesIO(image_data)).convert('RGB')
            uploaded_image_pixels = np.asarray(image)
            print("[DEBUG] Image converted to pixels directly in memory.")

            uploaded_embedding = verifier.get_embedding_from_pixels(uploaded_image_pixels)
            if uploaded_embedding is None:
                print("[DEBUG] No face was detected by the verifier.")
                return JsonResponse({'status': 'error', 'message': 'No face detected in the uploaded image.'}, status=400)
            print("[DEBUG] Embedding generated successfully.")

            if CACHED_EMBEDDINGS is None or len(CACHED_EMBEDDINGS) == 0:
                print("[DEBUG] No embeddings found in the cache.")
                return JsonResponse({'status': 'error', 'message': 'No faces registered in the database.'}, status=404)

            print("[DEBUG] Calculating distances against in-memory cache...")
            distances = np.linalg.norm(CACHED_EMBEDDINGS - uploaded_embedding, axis=1)
            
            min_distance_index = np.argmin(distances)
            min_distance = distances[min_distance_index]
            
            print(f"[DEBUG] Closest match found with distance: {min_distance:.4f}")

            if min_distance < verifier.threshold:
                matched_person = CACHED_PERSONS[min_distance_index]
                print(f"[DEBUG] Match found: {matched_person.name}")
                
                with open(matched_person.photo.path, "rb") as image_file:
                    encoded_photo = base64.b64encode(image_file.read()).decode('utf-8')

                # >>> পরিবর্তিত JSON রেসপন্স শুরু <<<
                return JsonResponse({
                    'status': 'success', 
                    'message': 'Face detected and matched.',
                    'subject_details': { 
                        'student_id': matched_person.student_id,  # নতুন ফিল্ড
                        'name': matched_person.name, 
                        'department': matched_person.department, 
                        'designation': matched_person.designation, # নতুন ফিল্ড
                        'photo': encoded_photo 
                    }
                })
            
            
            print("[DEBUG] No match found meeting the threshold.")
            return JsonResponse({'status': 'error', 'message': 'No matching face found in the database'}, status=404)
        except Exception as e:
            print("\n--- [DEBUG] AN UNEXPECTED ERROR OCCURRED ---")
            traceback.print_exc()
            print("------------------------------------------\n")
            return JsonResponse({'status': 'error', 'message': f'An internal server error occurred: {e}'}, status=500)
            
    return JsonResponse({'status': 'error', 'message': 'Only POST requests are allowed'}, status=405)

@staff_member_required
def bulk_upload_view(request):
    """
    JSON ফাইল থেকে বাল্ক স্টুডেন্ট আপলোড প্রসেস করে।
    GET রিকোয়েস্টে আপলোড ফর্ম দেখায়, POST রিকোয়েস্টে ফাইল প্রসেস করে।
    """
    global verifier, load_embeddings_into_cache
    
    if request.method == 'POST':
        if 'json_file' not in request.FILES:
            messages.error(request, "No JSON file was selected.")
            return redirect('bulk_upload')
        
        json_file = request.FILES['json_file']
        
        # verifier সার্ভিস চেক
        if not verifier:
            messages.error(request, "Face verification service is not available. Cannot process upload.")
            return redirect('bulk_upload')
            
        try:
            # ফাইলটি লোড করুন
            data = json.load(json_file)
            
            created_count = 0
            updated_count = 0
            failed_list = []
            
            # JSON-এর প্রতিটি আইটেমের জন্য লুপ চালান
            for student_data in data:
                try:
                    student_id = student_data.get('cardId')
                    if not student_id:
                        failed_list.append(f"Unknown (Missing cardId)")
                        continue

                    # 1. ছবি প্রসেস করা (Buffer থেকে Bytes > File)
                    # finalInfo.json-এর গঠন অনুযায়ী 'img' > 'data' (যা একটি int লিস্ট)
                    img_buffer = student_data.get('img', {}).get('data', [])
                    if not img_buffer:
                        failed_list.append(f"{student_id} (Missing image data)")
                        continue
                        
                    img_bytes = bytes(img_buffer) # int লিস্টকে বাইটে রূপান্তর
                    img_file = ContentFile(img_bytes, name=f"{student_id}.jpg")

                    # 2. ডেটাবেসে তৈরি বা আপডেট করা
                    person, created = Person.objects.update_or_create(
                        student_id=student_id,
                        defaults={
                            'name': student_data.get('cardName', 'N/A'),
                            'department': student_data.get('deptOffice', 'N/A'),
                            'designation': student_data.get('designation', 'N/A'),
                            'photo': img_file  # নতুন ছবি সেট করা
                        }
                    )
                    
                    # 3. এম্বেডিং জেনারেট করা (গুরুত্বপূর্ণ)
                    embedding = verifier.get_embedding_from_path(person.photo.path)
                    
                    if embedding is not None:
                        person.face_embedding = embedding.astype(np.float32).tobytes()
                        person.save(update_fields=['face_embedding'])
                        
                        if created:
                            created_count += 1
                        else:
                            updated_count += 1
                    else:
                        # যদি এম্বেডিং ফেইল হয়, পার্সনটি ডিলিট করে দিন এবং ফেইল লিস্টে যোগ করুন
                        failed_list.append(f"{student_id} (No face detected in photo)")
                        person.delete()

                except Exception as e:
                    print(f"Failed to process student {student_id}: {e}")
                    traceback.print_exc()
                    if 'student_id' in locals():
                        failed_list.append(f"{student_id} (Error: {e})")
                    else:
                        failed_list.append(f"Unknown entry (Processing error: {e})")
            
            # 4. সবশেষে ক্যাশ রি-লোড করুন (একবার)
            print("Bulk upload finished. Refreshing cache...")
            load_embeddings_into_cache()
            
            # 5. অ্যাডমিনকে রিপোর্ট দিন
            messages.success(request, f"Bulk upload complete. Created: {created_count}, Updated: {updated_count}, Failed: {len(failed_list)}.")
            if failed_list:
                messages.warning(request, f"Failed IDs: {', '.join(failed_list[:10])}{'...' if len(failed_list) > 10 else ''}")

        except json.JSONDecodeError:
            messages.error(request, "Invalid JSON file. Please check the file format.")
        except Exception as e:
            messages.error(request, f"An unexpected error occurred: {e}")
            traceback.print_exc()
            
        return redirect('bulk_upload')

    # GET request হলে শুধু ফর্মটি রেন্ডার করবে
    return render(request, 'face_auth/bulk_upload.html')
# --- AddPersonView এবং EditPersonView (ক্যাশ আপডেটসহ) ---

@method_decorator(staff_member_required, name='dispatch')
class AddPersonView(View):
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
@staff_member_required  # 1. শুধু অ্যাডমিন ডিলিট করতে পারবে
@require_POST           # 2. শুধুমাত্র POST রিকোয়েস্ট গ্রহণ করবে (নিরাপত্তার জন্য)
def delete_person_view(request, pk):
    """
    ডেটাবেস থেকে একজন ব্যক্তিকে এবং তার ছবি ডিলিট করে।
    """
    global load_embeddings_into_cache
    
    try:
        # খুঁজে বের করা
        person = get_object_or_404(Person, pk=pk)
        person_name = person.name
        
        # ক. ফাইল সিস্টেম থেকে ছবিটি ডিলিট করা (গুরুত্বপূর্ণ)
        # এটি না করলে সার্ভারে অপ্রয়োজনীয় ছবি জমা হতে থাকবে
        if person.photo:
            person.photo.delete(save=False) # save=False কারণ অবজেক্টটি马上 ডিলিট হবে

        # খ. ডেটাবেস থেকে Person অবজেক্টটি ডিলিট করা
        person.delete()
        
        # গ. ক্যাশ রি-লোড করা (সবচেয়ে গুরুত্বপূর্ণ)
        # এটি না করলে অ্যাপ মেমোরি থেকে ডিলিট হওয়া ব্যক্তিকে খুঁজে পাবে
        print(f"[CACHE] Person {person_name} deleted. Refreshing cache...")
        load_embeddings_into_cache()
        
        # ঘ. অ্যাডমিনকে মেসেজ দেখানো
        messages.success(request, f"Successfully deleted {person_name} from the database.")
        
    except Person.DoesNotExist:
        messages.error(request, "Person not found.")
    except Exception as e:
        messages.error(request, f"An error occurred while deleting: {e}")
        print(f"--- ERROR during deletion: {e} ---")
        traceback.print_exc()
        
    # ঙ. হোম পেজে রিডাইরেক্ট করা
    return redirect('home')
@method_decorator(staff_member_required, name='dispatch')
class EditPersonView(View):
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

# --- সমস্ত embedding আপডেট করার জন্য ভিউ ---
@staff_member_required
def recalculate_all_embeddings(request):
    if not verifier:
        return HttpResponse("Face verification service is not available.", status=503)

    people = Person.objects.all()
    updated_count = 0
    failed_count = 0

    for person in people:
        print(f"Recalculating for {person.name}...")
        if person.photo and hasattr(person.photo, 'path') and os.path.exists(person.photo.path):
            embedding = verifier.get_embedding_from_path(person.photo.path)
            if embedding is not None:
                person.face_embedding = embedding.astype(np.float32).tobytes()
                person.save(update_fields=['face_embedding'])
                updated_count += 1
            else:
                failed_count += 1
                print(f"  -> Could not detect face for {person.name}")
        else:
            failed_count += 1
            print(f"  -> Photo not found for {person.name}")

    load_embeddings_into_cache()
    message = f"Process finished. Successfully updated {updated_count} embeddings. Failed for {failed_count} persons."
    print(message)
    return redirect('home')

# --- নতুন: শুধুমাত্র Flutter অ্যাপের জন্য লগইন ভিউ ---
@csrf_exempt
def flutter_login(request):
    """
    Flutter অ্যাপ থেকে পাঠানো ইউজারনেম ও পাসওয়ার্ড পরীক্ষা করে এবং একটি টোকেন রিটার্ন করে।
    """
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