import tensorflow as tf
import numpy as np
import os
from PIL import Image
from mtcnn import MTCNN

# --- কাস্টম লেয়ার, যা মডেল লোড করার জন্য প্রয়োজন ---
# এই অংশটি পরিবর্তন করার প্রয়োজন নেই।
@tf.keras.utils.register_keras_serializable()
class L2Normalize(tf.keras.layers.Layer):
    """A custom layer to perform L2 normalization."""
    def __init__(self, **kwargs):
        super(L2Normalize, self).__init__(**kwargs)
    def call(self, inputs):
        return tf.math.l2_normalize(inputs, axis=1)

class FaceVerifier:
    """
    একটি ক্লাস যা ফেস ভেরিফিকেশন করার জন্য তৈরি।
    এটি শুরুর সময় মাত্র একবার মডেল এবং ডিটেক্টর লোড করে।
    """
    def __init__(self, model_path='face_embedding_model_final.keras', threshold=0.84):
        """
        ক্লাসটি ইনিশিয়ালাইজ করে এবং প্রয়োজনীয় মডেলগুলো লোড করে।
        :param model_path: আপনার ট্রেইন করা .keras মডেলের পাথ।
        :param threshold: কোন দূরত্বের নিচে থাকলে একই ব্যক্তি হিসেবে ধরা হবে।
        """
        print("Initializing FaceVerifier...")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at '{model_path}'. Please ensure the model exists.")
        
        self.image_size = (160, 160)
        self.threshold = threshold

        # 1. একবার ডিটেক্টর লোড করা
        print("Loading face detector (MTCNN)...")
        self.detector = MTCNN()

        # 2. একবার ভেরিফিকেশন মডেল লোড করা
        print(f"Loading face verification model from '{model_path}'...")
        try:
            self.model = tf.keras.models.load_model(
                model_path, 
                custom_objects={'L2Normalize': L2Normalize}
            )
            print("FaceVerifier initialized successfully. Ready to verify images.")
        except Exception as e:
            print(f"--- CRITICAL ERROR --- Could not load the model: {e}")
            raise e

    def _align_and_crop_face(self, image_pixels, face_data):
        """চোখের অবস্থানের উপর ভিত্তি করে মুখ অ্যালাইন ও ক্রপ করে।"""
        left_eye = face_data['keypoints']['left_eye']
        right_eye = face_data['keypoints']['right_eye']
        dY = right_eye[1] - left_eye[1]
        dX = right_eye[0] - left_eye[0]
        angle = np.degrees(np.arctan2(dY, dX))
        
        original_image = Image.fromarray(image_pixels)
        rotated_image = original_image.rotate(angle, expand=True, resample=Image.BICUBIC)
        rotated_pixels = np.asarray(rotated_image)
        
        new_results = self.detector.detect_faces(rotated_pixels)
        if not new_results: return None
        
        x1, y1, width, height = new_results[0]['box']
        face_pixels = rotated_pixels[y1:y1+height, x1:x1+width]
        return np.asarray(Image.fromarray(face_pixels).resize(self.image_size))

    def _preprocess_image(self, image_path):
        """
        ছবি লোড করে এবং মডেলের জন্য প্রস্তুত করে।
        --- FIX: এটি এখন প্রসেস করা এবং র' ছবির মধ্যে পার্থক্য করতে পারে ---
        """
        try:
            pixels = np.asarray(Image.open(image_path).convert('RGB'))
        except FileNotFoundError: 
            print(f"Error: Image not found at {image_path}")
            return None
        
        # যদি ছবিটি dataset_processed ফোল্ডার থেকে আসে, তাহলে ডিটেকশন প্রয়োজন নেই।
        if 'dataset_processed' in image_path:
            return np.asarray(Image.fromarray(pixels).resize(self.image_size))
        else:
            # শুধুমাত্র র' ছবির জন্য ফেস ডিটেকশন চালানো হবে।
            results = self.detector.detect_faces(pixels)
            if not results: 
                print(f"Warning: No face detected in {os.path.basename(image_path)}")
                return None
            return self._align_and_crop_face(pixels, results[0])

    def _get_embedding(self, image_path):
        """একটি ছবির জন্য embedding ভেক্টর তৈরি করে।"""
        face_pixels = self._preprocess_image(image_path)
        if face_pixels is None: 
            return None
        
        face_pixels = (face_pixels.astype('float32') / 127.5) - 1.0
        embedding = self.model.predict(np.expand_dims(face_pixels, axis=0), verbose=0)
        return embedding[0]

    def verify(self, image_path1, image_path2, show_details=False):
        """
        দুটি ছবির মধ্যে মুখ ভেরিফাই করে।
        :param image_path1: প্রথম ছবির পাথ।
        :param image_path2: দ্বিতীয় ছবির পাথ।
        :param show_details: বিস্তারিত তথ্য (যেমন দূরত্ব) প্রিন্ট করবে কিনা।
        :return: Boolean (True যদি একই ব্যক্তি হয়, False যদি ভিন্ন হয়)।
        """
        embedding1 = self._get_embedding(image_path1)
        if embedding1 is None:
            print(f"Could not process the first image: {os.path.basename(image_path1)}")
            return False

        embedding2 = self._get_embedding(image_path2)
        if embedding2 is None:
            print(f"Could not process the second image: {os.path.basename(image_path2)}")
            return False

        distance = np.linalg.norm(embedding1 - embedding2)
        is_same_person = distance < self.threshold
        
        if show_details:
            print("\n--- Verification Details ---")
            print(f"Image 1: {os.path.basename(image_path1)}")
            print(f"Image 2: {os.path.basename(image_path2)}")
            print(f"Distance: {distance:.4f}")
            print(f"Threshold: {self.threshold}")
            print(f"Result: {'SAME PERSON' if is_same_person else 'DIFFERENT PEOPLE'}")
            print("--------------------------\n")

        return is_same_person

# --- ক্লাসটি কীভাবে ব্যবহার করবেন তার উদাহরণ ---
if __name__ == '__main__':
    # এই অংশটি শুধুমাত্র এই ফাইলটি সরাসরি চালালে রান হবে।
    # আপনার প্রজেক্টে এই ক্লাস ইম্পোর্ট করে ব্যবহার করবেন।
    
    # 1. ক্লাসটি একবার ইনিশিয়ালাইজ করুন
    # এটি মডেল লোড করবে
    try:
        verifier = FaceVerifier(threshold=0.84)
        
        # --- Test Case 1: একই ব্যক্তির দুটি ছবি ---
        print("--- Testing with two images of the SAME person ---")
        # অনুগ্রহ করে এখানে আপনার ডেটাসেটের দুটি একই ব্যক্তির ছবির পাথ দিন
        same_person_img1 = r"dataset_processed\Salman\5ae82881-43d0-4faa-aa97-0440a3be79a1.jpg"
        same_person_img2 = r"dataset_processed\Salman\4f240217-4d13-4995-bd39-8636e10895c5.jpg"
        
        if os.path.exists(same_person_img1) and os.path.exists(same_person_img2):
            result_same = verifier.verify(same_person_img1, same_person_img2, show_details=True)
            print(f"Verification successful. Are they the same person? -> {result_same}\n")
        else:
            print("Warning: 'Same person' example images not found. Please update the paths.")

        # --- Test Case 2: ভিন্ন ব্যক্তির দুটি ছবি ---
        print("\n--- Testing with two images of DIFFERENT people ---")
        # অনুগ্রহ করে এখানে আপনার ডেটাসেটের দুটি ভিন্ন ব্যক্তির ছবির পাথ দিন
        diff_person_img1 = r"dataset_processed\Salman\5ae82881-43d0-4faa-aa97-0440a3be79a1.jpg"
        diff_person_img2 = r"dataset_processed\Al_amin\0ffff056-5383-4ea1-b9e7-e8225cc25590.jpg"
        
        if os.path.exists(diff_person_img1) and os.path.exists(diff_person_img2):
            result_diff = verifier.verify(diff_person_img1, diff_person_img2, show_details=True)
            print(f"Verification successful. Are they the same person? -> {result_diff}\n")
        else:
            print("Warning: 'Different people' example images not found. Please update the paths.")

    except FileNotFoundError as e:
        print(e)
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

