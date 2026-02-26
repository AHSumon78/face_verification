import os
from celery import Celery

# Django 'settings' মডিউল সেট করুন
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'my_university_project.settings')

# 'windows_project' হলো আপনার প্রজেক্টের নাম
app = Celery('windows_project')

# Django settings থেকে কনফিগারেশন লোড করুন
app.config_from_object('django.conf:settings', namespace='CELERY')

# আপনার সব অ্যাপের tasks.py ফাইল স্বয়ংক্রিয়ভাবে খুঁজে বের করুন
app.autodiscover_tasks()