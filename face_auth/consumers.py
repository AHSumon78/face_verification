# face_auth/consumers.py (সংশোধিত)

import json
from channels.generic.websocket import AsyncWebsocketConsumer

class AlertConsumer(AsyncWebsocketConsumer):
    async def connect(self):
        # 1. ড্যাশবোর্ডের সমস্ত অ্যাডমিনদের জন্য গ্রুপ নেম
        self.group_name = 'admin_alerts' # ⭐ এই নামটি api_views.py এর সাথে মিলতে হবে

        # 2. Channel Layer-এ গ্রুপে যুক্ত হন
        await self.channel_layer.group_add(
            self.group_name,
            self.channel_name
        )

        await self.accept()

    async def disconnect(self, close_code):
        # গ্রুপ থেকে সংযোগ বিচ্ছিন্ন করুন
        await self.channel_layer.group_discard(
            self.group_name,
            self.channel_name
        )

    # 3. Message handler: যখন group_send() এ 'type': 'send_alert' থাকে, তখন এটি কল হবে
    # (আমরা এটিকেই backend-এ ব্যবহার করব)
    async def send_alert(self, event):
        # ⭐ সংশোধন: ডেটা সরাসরি event['data'] থেকে নেওয়া হয়েছে ⭐
        alert_data = event['data']

        # WebSocket-এর মাধ্যমে ক্লায়েন্টকে JSON মেসেজ পাঠান
        await self.send(text_data=json.dumps({
            # 'type' field is often used by the client to filter messages
            'type': 'alert_notification', 
            'data': alert_data # এটিই আমাদের {type: 'BANNED_ALERT', message: '...'} ডেটা
        }))

    # আমরা ক্লায়েন্ট থেকে কোনো মেসেজ আশা করি না, তাই receive মেথড খালি থাকলো
    pass