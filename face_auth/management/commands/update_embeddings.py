from django.core.management.base import BaseCommand
from face_auth.models import Person
from face_auth.face_verifier import FaceVerifier
from django.conf import settings
import os
import numpy as np

class Command(BaseCommand):
    help = 'Re-calculates and updates face embeddings for all Person objects in the database using the latest model.'

    def handle(self, *args, **kwargs):
        self.stdout.write(self.style.SUCCESS("Starting face embedding update process..."))

        # --- আমাদের কাস্টম FaceVerifier ক্লাসটি লোড করা ---
        try:
            model_path = os.path.join(settings.BASE_DIR, 'ml_models', 'face_embedding_model_final.keras')
            verifier = FaceVerifier(model_path=model_path)
        except Exception as e:
            self.stderr.write(self.style.ERROR(f"Failed to load the FaceVerifier model: {e}"))
            return

        people = Person.objects.all()
        updated_count = 0
        failed_count = 0

        self.stdout.write(f"Found {len(people)} people to process.")

        for person in people:
            self.stdout.write(f"Processing {person.name}...")
            
            # ছবির পাথ পরীক্ষা করা
            if not person.photo or not os.path.exists(person.photo.path):
                self.stdout.write(self.style.WARNING(f"  - Photo for {person.name} not found. Skipping."))
                failed_count += 1
                continue

            # আমাদের নতুন মডেল দিয়ে embedding তৈরি করা
            embedding = verifier._get_embedding(person.photo.path)

            if embedding is not None:
                # নতুন embedding-কে বাইট হিসেবে সেভ করা
                person.face_embedding = embedding.astype(np.float32).tobytes()
                person.save(update_fields=['face_embedding'])
                self.stdout.write(self.style.SUCCESS(f"  - Successfully updated embedding for {person.name}."))
                updated_count += 1
            else:
                self.stdout.write(self.style.WARNING(f"  - Could not detect a face for {person.name}. Skipping."))
                failed_count += 1
        
        self.stdout.write("\n" + "="*30)
        self.stdout.write(self.style.SUCCESS("Update process finished!"))
        self.stdout.write(f"Successfully updated: {updated_count}")
        self.stdout.write(f"Failed or skipped: {failed_count}")
        self.stdout.write("="*30)
