import json
import os
import io
import base64
import numpy as np
from PIL import Image
from django.core.management.base import BaseCommand, CommandError
from django.conf import settings
from django.core.files.base import ContentFile

# আপনার মডেল এবং FaceEmbedder ইম্পোর্ট করুন
from face_auth.models import Person, face_directory_path
# ধরে নিচ্ছি আপনার FaceEmbedder class টি face_auth.face_embedder মডিউলে আছে
from face_auth.face_embedder.faceEmbedder import FaceEmbedder 
from face_auth.views import load_embeddings_into_cache # ক্যাশ রিফ্রেশ করার জন্য

# আপনাকে নিশ্চিত করতে হবে যে 'verifier' অবজেক্টটি FaceEmbedder-এর একটি ইনস্ট্যান্স
# অথবা এর একটি ইনস্ট্যান্স তৈরি করতে হবে। 
# ম্যানেজমেন্ট কমান্ডে ভিউ-এর মতো গ্লোবাল ভেরিয়েবল ব্যবহার করা উচিত নয়।

class Command(BaseCommand):
    help = 'Loads face data from finalInfo.json into the Person model and generates embeddings.'

    def handle(self, *args, **options):
        # 1. FaceEmbedder ইনিশিয়ালাইজ করুন (মডেল লোড হবে)
        try:
            embedder = FaceEmbedder()
        except Exception as e:
            raise CommandError(f"Failed to initialize FaceEmbedder: {e}")

        # 2. JSON ফাইলের পাথ
        # আপনার প্রয়োজন অনুযায়ী পাথ পরিবর্তন করুন
        json_file_path = 'finalInfo.json' 
        if not os.path.exists(json_file_path):
            raise CommandError(f"JSON file not found at: {json_file_path}")

        self.stdout.write(self.style.NOTICE(f"Loading data from {json_file_path}..."))

        with open(json_file_path, 'r') as f:
            data = json.load(f)

        people_to_create = []
        embed_count = 0
        skip_count = 0

        for item in data:
            try:
                card_id = item.get('cardId')
                
                # Check if the Person already exists
                if Person.objects.filter(student_id=card_id).exists():
                    self.stdout.write(self.style.WARNING(f"Skipping existing student: {card_id}"))
                    skip_count += 1
                    continue

                # 3. ছবির বাইনারি ডেটা থেকে ফাইল তৈরি করা
                img_data_list = item['img']['data']
                img_bytes = bytes(img_data_list)
                
                # Create PIL Image from bytes
                image = Image.open(io.BytesIO(img_bytes)).convert('RGB')
                
                # 4. এম্বেডিং জেনারেট করা
                embedding = embedder.get_embedding_from_pixels(image)
                
                if embedding is None:
                    self.stdout.write(self.style.WARNING(f"Face NOT detected for ID: {card_id}. Skipping embedding."))
                    embedding_bytes = None
                else:
                    embedding_bytes = embedding.astype(np.float32).tobytes()
                    embed_count += 1

                # 5. Django ContentFile তৈরি করা এবং সেভ করা
                # কাস্টম ফাইল নেম তৈরি করা (যেমন: faces/2110176118.jpg)
                file_name = f"{card_id}.jpg" 
                
                # Save the image content (img_bytes) as a ContentFile
                img_file = ContentFile(img_bytes) 
                
                # 6. Person মডেল অবজেক্ট তৈরি করা
                person = Person(
                    student_id=card_id,
                    name=item.get('cardName', 'N/A'),
                    department=item.get('deptOffice', 'N/A'),
                    designation=item.get('designation', 'N/A'),
                    face_embedding=embedding_bytes
                )
                
                # 7. ImageField এ ফাইল সেভ করা
                # Django save() কে কল করার আগে ContentFile সেভ করলে, এটি face_directory_path ব্যবহার করবে।
                person.photo.save(file_name, img_file, save=False)
                people_to_create.append(person)

            except Exception as e:
                self.stdout.write(self.style.ERROR(f"Error processing item {item.get('cardId', 'Unknown')}: {e}"))

        # 8. বাল্ক ইনসার্ট করা
        Person.objects.bulk_create(people_to_create)

        # 9. ক্যাশ রিফ্রেশ করা
        try:
            load_embeddings_into_cache()
        except NameError:
             self.stdout.write(self.style.WARNING("Cannot refresh cache. Ensure load_embeddings_into_cache is accessible and defined."))
        
        total_created = len(people_to_create)
        self.stdout.write(self.style.SUCCESS(f"\nSuccessfully loaded {total_created} new records."))
        self.stdout.write(self.style.SUCCESS(f"Embeddings generated for {embed_count} records."))
        self.stdout.write(self.style.WARNING(f"Skipped {skip_count} existing records."))


# **গুরুত্বপূর্ণ নোট:** এই কমান্ডটি কাজ করার জন্য আপনাকে অবশ্যই আপনার `models.py` এ 
# `face_directory_path` ফাংশনটি সংজ্ঞায়িত করতে হবে।