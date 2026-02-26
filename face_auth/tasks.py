import os
import json
import traceback
import numpy as np
from celery import shared_task
from django.core.files.base import ContentFile
from .models import Person

# ভিউ থেকে ভেরিফায়ার এবং ক্যাশ লোডার ইম্পোর্ট করুন
# (নিশ্চিত করুন যে এগুলো core.py বা যে ফাইল থেকে আসে, তা সঠিক)
from .views.core import verifier, load_embeddings_into_cache

# এই টাস্কটি ব্যাকগ্রাউন্ডে চলবে
@shared_task
def process_bulk_upload_from_json(file_path):
    """
    একটি সেভ করা JSON ফাইলের পাথ থেকে বাল্ক আপলোড প্রসেস করে।
    """
    print(f"[CELERY TASK] Starting bulk upload from: {file_path}")
    
    # verifier সার্ভিস চেক
    if not verifier:
        print("[CELERY TASK] ERROR: Face verification service is not available.")
        return "Error: Verifier not available."

    created_count = 0
    updated_count = 0
    failed_list = []

    try:
        # সেভ করা ফাইলটি খুলুন
        with open(file_path, 'r') as f:
            data = json.load(f)

        for student_data in data:
            try:
                student_id = student_data.get('cardId')
                if not student_id:
                    failed_list.append("Unknown (Missing cardId)")
                    continue

                img_buffer = student_data.get('img', {}).get('data', [])
                if not img_buffer:
                    failed_list.append(f"{student_id} (Missing image data)")
                    continue
                    
                img_bytes = bytes(img_buffer)
                img_file = ContentFile(img_bytes, name=f"{student_id}.jpg")

                person, created = Person.objects.update_or_create(
                    student_id=student_id,
                    defaults={
                        'name': student_data.get('cardName', 'N/A'),
                        'department': student_data.get('deptOffice', 'N/A'),
                        'designation': student_data.get('designation', 'N/A'),
                        'photo': img_file
                    }
                )
                
                # এম্বেডিং জেনারেট করা
                embedding = verifier.get_embedding_from_path(person.photo.path)
                
                if embedding is not None:
                    person.face_embedding = embedding.astype(np.float32).tobytes()
                    person.save(update_fields=['face_embedding'])
                    
                    if created: created_count += 1
                    else: updated_count += 1
                else:
                    failed_list.append(f"{student_id} (No face detected)")
                    person.delete()

            except Exception as e:
                print(f"[CELERY TASK] Failed to process student {student_id}: {e}")
                traceback.print_exc()
                if 'student_id' in locals():
                    failed_list.append(f"{student_id} (Error: {e})")

        # সবশেষে ক্যাশ রি-লোড করুন
        print("[CELERY TASK] Bulk upload finished. Refreshing cache...")
        load_embeddings_into_cache()

        result_message = f"Task Complete. Created: {created_count}, Updated: {updated_count}, Failed: {len(failed_list)}."
        print(result_message)
        
        # টেম্পোরারি ফাইলটি ডিলিট করে দিন
        os.remove(file_path)
        
        return result_message

    except Exception as e:
        print(f"[CELERY TASK] CRITICAL ERROR: {e}")
        traceback.print_exc()
        # ফাইলটি ডিলিট করুন যেন এটি বারবার চেষ্টা না করে
        if os.path.exists(file_path):
            os.remove(file_path)
        return f"Critical Error: {e}"
    
@shared_task
def recalculate_all_embeddings_task():
    """
    ব্যাকগ্রাউন্ড টাস্ক: ডাটাবেসের সমস্ত ফেস এম্বেডিং পুনরায় গণনা করে।
    """
    print("[CELERY TASK] Starting recalculation of all embeddings...")

    if not verifier:
        print("[CELERY TASK] ERROR: Face verification service is not available.")
        return "Error: Verifier not available."

    try:
        people = Person.objects.all()
        updated_count = 0
        failed_count = 0

        for person in people:
            # Celery টার্মিনালে স্ট্যাটাস দেখানোর জন্য প্রিন্ট করুন
            print(f"[CELERY TASK] Recalculating for {person.name}...")
            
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

        # সবশেষে, ক্যাশ রি-লোড করুন
        print("[CELERY TASK] Recalculation finished. Refreshing cache...")
        load_embeddings_into_cache()
        
        message = f"Task Complete. Successfully updated {updated_count} embeddings. Failed for {failed_count} persons."
        print(f"[CELERY TASK] {message}")
        return message

    except Exception as e:
        message = f"Critical Error during recalculation: {e}"
        print(f"[CELERY TASK] {message}")
        traceback.print_exc()
        return message