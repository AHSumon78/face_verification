import torch
import numpy as np
import os
import cv2
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image
from torchvision import transforms # এটি আর সরাসরি ব্যবহার না হলেও, কিছু ক্ষেত্রে দরকার হতে পারে
import sys

# --- CONFIGURATION ---
# আপনার Django প্রজেক্টের রুট থেকে আপেক্ষিক পাথ
FINE_TUNED_MODEL_PATH = 'face_embedder/fine_tuned_facenet.pt' 
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Embedding device set to: {DEVICE}")

# --- PYTORCH FACE EMBEDDER CLASS (FINAL VERSION) ---
class FaceEmbedder:
    def __init__(self):
        
        # 1. MTCNN ফেস ডিটেক্টর লোড: ফেস ক্রপিং, অ্যালাইনমেন্ট, এবং FaceNet-এর জন্য টেনসর প্রসেসিং
        self.detector = MTCNN(
            image_size=160, 
            margin=0, 
            min_face_size=10,
             # ডিটেকশন রেট বাড়ানোর জন্য ছোট মুখও শনাক্ত করবে
            post_process=True, # MTCNN নিজেই টেনসর তৈরি করে দেবে
            device=DEVICE
        )

        # 2. FaceNet মডেল লোড: সেভ করা ফাইন-টিউনড ওজন সহ
        try:
            # মডেল পাথের absolute path তৈরি করা
            base_dir = os.path.dirname(os.path.abspath(__file__))
            # যেহেতু FINE_TUNED_MODEL_PATH আপেক্ষিক পাথ, তাই এটি ঠিক করতে os.path.join ব্যবহার
            # (যদি এটি শুধু 'fine_tuned_facenet.pt' হতো, তবে os.path.join(base_dir, 'fine_tuned_facenet.pt') হতো)
            
            # সতর্কতা: যদি আপনার __file__ ফোল্ডারে মডেল না থাকে, তবে সঠিক আপেক্ষিক পাথ দিন।
            # আমরা ধরে নিচ্ছি আপনার মডেলটি আপেক্ষিক পাথে ঠিকই আছে, তাই শুধু লোড করার জন্য পথ তৈরি করা হলো।
            model_path = os.path.join(os.path.dirname(base_dir), FINE_TUNED_MODEL_PATH)
            
            # মডেল লোড করা
            self.rec_model = InceptionResnetV1(pretrained=None, num_classes=0).eval().to(DEVICE)
            self.rec_model.load_state_dict(
                torch.load(model_path, map_location=DEVICE), 
                strict=False
            )
            print(f"PyTorch FaceNet model loaded successfully from: {model_path}")
        except Exception as e:
            print(f"❌ Error loading FaceNet model '{model_path}': {e}")
            sys.exit(1)


    def get_embedding(self, image_path):
        """Image path থেকে embedding generate করে।"""
        try:
            # PIL Image ব্যবহার করা
            image = Image.open(image_path).convert('RGB')
            if image is None:
                print("❌ Image not found or unreadable.")
                return None
            
            return self.get_embedding_from_pixels(image)
        except FileNotFoundError:
            print(f"❌ Image file not found at {image_path}")
            return None
        except Exception as e:
            print(f"❌ Error in get_embedding: {e}")
            return None

    def get_embedding_from_pixels(self, image_pixels):
        """Direct PIL Image অবজেক্ট বা NumPy image array থেকে embedding generate করে।"""
        try:
            if image_pixels is None:
                print("❌ Image pixels are None.")
                return None

            # NumPy array (যেমন cv2 থেকে আসা) হলে PIL Image-এ কনভার্ট করা
            if isinstance(image_pixels, np.ndarray):
                 # CV2 ইমেজ BGR ফরম্যাটে থাকে, এটিকে RGB তে কনভার্ট করতে হবে
                 image_pixels = cv2.cvtColor(image_pixels, cv2.COLOR_BGR2RGB)
                 image_pixels = Image.fromarray(image_pixels)
            
            # MTCNN দিয়ে ফেস ক্রপিং, অ্যালাইনমেন্ট, এবং টেনসর তৈরি
            face_tensor = self.detector(image_pixels) 

            if face_tensor is None:
                print("❌ No face detected.")
                return None
            
            # MTCNN যদি একটি টেনসর রিটার্ন করে (post_process=True), তাহলে আমরা নিশ্চিত করি যে এটি 4D (ব্যাচ সাইজ 1)
            if face_tensor.dim() == 3:
                face_tensor = face_tensor.unsqueeze(0)
            
            face_tensor = face_tensor.to(DEVICE)
            
            # এম্বেডিং জেনারেশন
            with torch.no_grad():
                embedding = self.rec_model(face_tensor).cpu().numpy()[0]
                
            return embedding # (512,) numpy array

        except Exception as e:
            print(f"❌ Error processing image pixels: {e}")
            return None

# --- EXAMPLE USAGE (উদাহরণ ব্যবহার) ---
if __name__ == '__main__':
    print("\nInitialization test complete. Embedder class is ready.")