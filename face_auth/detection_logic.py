# face_auth/detection_logic.py

from django.utils import timezone
from face_auth.models import AccessLog # AccessLog মডেল ইমপোর্ট করা হয়েছে

# কনস্ট্যান্ট সেট করা
FAILED_ATTEMPTS_THRESHOLD = 5 # কতগুলি ব্যর্থ প্রচেষ্টা
TIME_WINDOW_MINUTES = 5       # কত মিনিটের মধ্যে

def check_for_suspicious_activity(access_log_instance):
    """
    Checks the newly created AccessLog instance for two types of suspicious activity:
    1. Banned person successfully entering (BANNED_ALERT).
    2. Spike in failed access attempts (SPIKE_ALERT).

    Returns a dictionary alert_data if an alert is triggered, otherwise None.
    """
    alert_data = None
    log = access_log_instance

    # ----------------------------------------------------
    # A. BANNED User Alert (ব্যক্তি যদি Banned হয় এবং প্রবেশ করে)
    # ----------------------------------------------------
    if log.is_success and log.person and log.person.is_banned:
        alert_data = {
            'type': 'BANNED_ALERT',
            'severity': 'CRITICAL',
            'timestamp': log.timestamp.isoformat(),
            'message': f"🚫 BANNED PERSON DETECTED! {log.person.name} ({log.person.student_id}) gained access.",
            'details': f"Log ID: {log.id}, Source: {log.source}"
        }
        return alert_data # এই ক্ষেত্রে অন্য কোনো চেক করার প্রয়োজন নেই

    # ----------------------------------------------------
    # B. SPIKE in Failed Attempts (অস্বাভাবিক সংখ্যক ব্যর্থ প্রচেষ্টা)
    # ----------------------------------------------------
    if not log.is_success:
        
        # সময়সীমা নির্ধারণ করা
        time_limit = timezone.now() - timezone.timedelta(minutes=TIME_WINDOW_MINUTES)
        
        # গত ৫ মিনিটে একই সোর্স থেকে মোট ব্যর্থ প্রচেষ্টা গণনা করা
        recent_failed_attempts = AccessLog.objects.filter(
            source=log.source,
            is_success=False,
            timestamp__gte=time_limit
        ).count()

        if recent_failed_attempts >= FAILED_ATTEMPTS_THRESHOLD:
            # যদি থ্রেশহোল্ড অতিক্রম করে, অ্যালার্ট ট্রিগার করুন
            alert_data = {
                'type': 'SPIKE_ALERT',
                'severity': 'HIGH',
                'timestamp': log.timestamp.isoformat(),
                'message': f"🚨 ACCESS SPIKE: {recent_failed_attempts} failed attempts from {log.source} in {TIME_WINDOW_MINUTES} minutes.",
                'details': f"Possible DoS or unauthorized access attempt spike."
            }

    return alert_data