from django.urls import path
from .views import web_views, api_views

# --- 1. Flutter অ্যাপ এবং অন্যান্য API-এর জন্য URL (api_patterns) ---
api_patterns = [
    # API Endpoints
    path('api/detect-face/', api_views.detect_face_endpoint, name='detect_face_endpoint'),
    path('api/flutter-login/', api_views.flutter_login, name='flutter_login'),
    path('api/face-check/', api_views.check_face_endpoint, name='check_face_endpoint_api'),
    path('api/staff/submit-photo-update/', api_views.staff_assisted_photo_update, name='staff_assisted_photo_update_api'),
]

# --- 2. অ্যাডমিন প্যানেল (ওয়েব) এর জন্য URL (web_patterns) ---
web_patterns = [
    # Auth
    path('login/', web_views.CustomLoginView.as_view(), name='login'),
    path('logout/', web_views.CustomLogoutView.as_view(), name='logout'),
    
    # Home & List
    path('', web_views.home, name='home'),
    path('student-list/', web_views.student_list_view, name='student_list'),
    
    # Person CRUD
    path('add/', web_views.AddPersonView.as_view(), name='add_person'),
    path('edit/<str:pk>/', web_views.EditPersonView.as_view(), name='edit_person'), # student_id ব্যবহার করা হয়েছে
    path('delete/<str:pk>/', web_views.delete_person_view, name='delete_person'), # student_id ব্যবহার করা হয়েছে
    
    # Photo Update Flow (Staff Assisted)
    path('photo-update/staff-start/', web_views.photo_update_start_view, name='photo_update_start_staff'),
    path('photo-update/final-process/', web_views.process_final_photo_request, name='process_final_photo_request'),

    # Photo Request Review (আপনার সর্বশেষ চাহিদা অনুযায়ী, লিস্ট পেজে সব ছবি)
    path(
        'photo-requests/pending/', 
        web_views.pending_requests_list, 
        name='pending_requests_list' # Quick review list দেখানোর জন্য
    ),
    
    # Photo Request Action (Approve/Reject)
    # আপনার দরকারি approve/reject URL প্যাটার্ন, যা Quick Review পেজ থেকে ব্যবহৃত হবে।
    path(
        'request/<int:request_id>/<str:action>/', 
        web_views.approve_photo_request, 
        name='approve_or_reject_photo_request' 
    ),
    
    # Utilites
    path('success/', web_views.success_view, name='success_page'),
    path('face-check/', web_views.face_check_view, name='face_check_page'), 
    path('bulk-upload/', web_views.bulk_upload_view, name='bulk_upload'),
    path('recalculate-embeddings/', web_views.recalculate_all_embeddings, name='recalculate_embeddings'),
]

# দুটি প্যাটার্নকে একসাথে যোগ করা হলো
urlpatterns = api_patterns + web_patterns