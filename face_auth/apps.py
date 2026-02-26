from django.apps import AppConfig
import sys

class FaceAuthConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'face_auth'
    
    # (১) আমরা আমাদের নিজেদের ফ্ল্যাগ 'ready_ran' তৈরি করলাম
    ready_ran = False

    def ready(self):
        """
        অ্যাপ্লিকেশন চালু হওয়ার সময় এই কোডটি চলে।
        মডেল এবং ক্যাশ লোড করার জন্য ব্যবহৃত হয়।
        """
        
        # (২) আমরা চেক করছি এটি কোনো ম্যানেজমেন্ট কমান্ড কিনা (যেমন migrate)
        is_management_command = any(
            cmd in sys.argv for cmd in ['makemigrations', 'migrate', 'collectstatic']
        )
        
        # (৩) আমরা 'self.is_ready'-এর বদলে আমাদের নিজস্ব ফ্ল্যাগ 'self.ready_ran' চেক করছি
        if not is_management_command and not self.ready_ran:
            # (৪) ফ্ল্যাগটিকে True সেট করছি যেন এই কোড আর দ্বিতীয়বার না চলে
            self.ready_ran = True
            
            print("--- FaceAuthConfig.ready() [START] ---")
            
            # এখন আমরা ভেরিফায়ার এবং ক্যাশ লোড করবো
            try:
                # views.core থেকে ইম্পোর্ট করা হচ্ছে
                from .views import core as face_auth_core
                
                # ভেরিফায়ার ইনিশিয়ালাইজেশন
                # (আপনার core.py ফাইলটি ইম্পোর্ট করলেই মডেল লোড হয়,
                # তাই আলাদা করে কল করার দরকার নেই)
                if face_auth_core.verifier:
                    print("Verifier initialized successfully from core.")
                
                # ক্যাশ লোড করা
                print("Calling load_embeddings_into_cache() from AppConfig...")
                face_auth_core.load_embeddings_into_cache()
                
                print("--- FaceAuthConfig.ready() [COMPLETE] ---")
                
            except Exception as e:
                print(f"--- ERROR in FaceAuthConfig.ready(): {e} ---")
                import traceback
                traceback.print_exc()
                
        elif self.ready_ran:
            print("FaceAuthConfig.ready() was called again, but setup is already complete. Skipping.")
        else:
            print("FaceAuthConfig.ready() called by a management command. Skipping model setup.")