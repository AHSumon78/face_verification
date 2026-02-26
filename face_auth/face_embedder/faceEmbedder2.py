import numpy as np
import os
import cv2
from PIL import Image
import sys
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer

# 🚀 DLib লাইব্রেরি আমদানি
import dlib 

# --- L2Normalize কাস্টম লেয়ার রেজিস্ট্রেশন (পরিবর্তন নেই) ---
@tf.keras.utils.register_keras_serializable()
class L2Normalize(Layer):
    def __init__(self, axis=-1, **kwargs):
        super(L2Normalize, self).__init__(**kwargs)
        self.axis = axis

    def call(self, inputs):
        return inputs / tf.norm(inputs, axis=self.axis, keepdims=True)

    def get_config(self):
        config = super(L2Normalize, self).get_config()
        config.update({'axis': self.axis})
        return config
# ----------------------------------------------


# --- CONFIGURATION ---
KERAS_MODEL_PATH = 'face_embedder/mobilenetv2_embedding_115_final.keras' 
INPUT_IMAGE_SIZE = 224
EMBEDDING_SIZE = 128

# ⚠️ আপনার সঠিক অ্যাবসলিউট পাথ ব্যবহার করুন:
DLIB_PREDICTOR_PATH = r'E:\University_project\my_university_project\face_auth\face_embedder\shape_predictor_68_face_landmarks.dat' 
# DLib-এর সাথে Align করার জন্য স্থির চোখের কেন্দ্র
DESIRED_LEFT_EYE = (0.35, 0.35) 
print(f"Keras Embedding size: {EMBEDDING_SIZE}")


# --- Helper Function for DLib Alignment (পরিবর্তন নেই) ---
def align_face_dlib(img_np, predictor, desired_face_size=115, desired_left_eye=DESIRED_LEFT_EYE):
    """DLib ব্যবহার করে মুখ ডিটেক্ট করে এবং ডিটারমিনিস্টিক্যালি অ্যালাইন করে।"""
    detector = dlib.get_frontal_face_detector()
    
    # সংবেদনশীলতা বাড়াতে আপস্কেলিং 3 এ সেট করা হলো 
    dets = detector(img_np, 3) 
    
    if len(dets) == 0:
        return None, "No face detected"
    
    shape = predictor(img_np, dets[0])
    left_eye_center = np.mean([(shape.part(i).x, shape.part(i).y) for i in range(36, 42)], axis=0)
    right_eye_center = np.mean([(shape.part(i).x, shape.part(i).y) for i in range(42, 48)], axis=0)

    dY = right_eye_center[1] - left_eye_center[1]
    dX = right_eye_center[0] - left_eye_center[0]
    angle = np.degrees(np.arctan2(dY, dX))
    dist = np.sqrt((dX ** 2) + (dY ** 2))
    desired_dist = desired_left_eye[0] * 2 * desired_face_size 
    scale = desired_dist / dist

    eyes_center = ((left_eye_center[0] + right_eye_center[0]) // 2,
                   (left_eye_center[1] + right_eye_center[1]) // 2)

    M = cv2.getRotationMatrix2D(center=eyes_center, angle=angle, scale=scale)

    tX = desired_left_eye[0] * desired_face_size
    tY = desired_left_eye[1] * desired_face_size
    
    M[0, 2] += (tX - left_eye_center[0] * M[0, 0] - left_eye_center[1] * M[0, 1])
    M[1, 2] += (tY - left_eye_center[0] * M[1, 0] - left_eye_center[1] * M[1, 1])

    aligned_face = cv2.warpAffine(img_np, M, (desired_face_size, desired_face_size), 
                                   flags=cv2.INTER_CUBIC)
    
    # 0-255 থেকে -1 থেকে 1 এ নরম্যালাইজ
    preprocessed_input = ((aligned_face.astype('float32') / 255.0) * 2.0) - 1.0
    
    # Keras প্রত্যাশা করে (1, H, W, 3)
    return np.expand_dims(preprocessed_input, axis=0), None

# --- HYBRID FACE EMBEDDER CLASS ---
class FaceEmbedder:
    def __init__(self):
        
        # 1. DLib ফেস ডিটেক্টর এবং ল্যান্ডমার্ক লোড
        if not os.path.exists(DLIB_PREDICTOR_PATH):
            print(f"❌ FATAL ERROR: DLib predictor not found at {DLIB_PREDICTOR_PATH}. Check your path.")
            sys.exit(1)
            
        self.predictor = dlib.shape_predictor(DLIB_PREDICTOR_PATH)
        
        # 2. Keras MobileNetV2 মডেল লোড (আগের মতো)
        try:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(os.path.dirname(base_dir), KERAS_MODEL_PATH)
            
            self.rec_model = load_model(
                model_path, 
                custom_objects={'L2Normalize': L2Normalize}
            )
            self.rec_model.trainable = False 
            
            print(f"✅ Keras MobileNetV2 model loaded successfully from: {model_path}")
        except Exception as e:
            print(f"❌ Error loading Keras model '{model_path}': {e}")
            sys.exit(1)

    # 💡 এই মেথডটি এখন দুটি ইনপুট টাইপ হ্যান্ডেল করবে: PIL.Image এবং NumPy Array (CV2 Frame)
    def get_embedding_from_pixels(self, image_pixels):
        """Direct PIL Image অবজেক্ট বা NumPy image array থেকে embedding generate করে।"""
        try:
            if image_pixels is None:
                print("❌ Image pixels are None.")
                return None

            # 1. NumPy Array (CV2 Frame) বা PIL Image কে DLib/OpenCV এর জন্য প্রস্তুত করা 
            if isinstance(image_pixels, np.ndarray):
                # CV2 ফ্রেম BGR এ থাকলে RGB তে কনভার্ট করা
                if image_pixels.ndim == 3 and image_pixels.shape[-1] == 3:
                    # CV2 ডিফল্ট BGR এ থাকে, DLib/PIL এর জন্য RGB তে কনভার্ট
                    img_np_rgb = cv2.cvtColor(image_pixels, cv2.COLOR_BGR2RGB)
                else:
                    img_np_rgb = image_pixels
            elif isinstance(image_pixels, Image.Image):
                # PIL Image (ধরা হলো RGB তে কনভার্ট করা আছে)
                img_np_rgb = np.array(image_pixels)
            else:
                raise TypeError("Input must be a PIL Image or NumPy array.")
            
            # 2. DLib/OpenCV দ্বারা ফেস ডিটেকশন ও অ্যালাইনমেন্ট 
            # এটি (1, 115, 115, 3) NumPy অ্যারে রিটার্ন করে, বা ফেস না পেলে None
            preprocessed_input, error = align_face_dlib(img_np_rgb, self.predictor, INPUT_IMAGE_SIZE)

            if preprocessed_input is None:
                print(f"❌ No face detected: {error}")
                return None
            
            # 3. Keras-এ Tensor রূপান্তর
            input_tensor = tf.convert_to_tensor(preprocessed_input)

            # 4. এম্বেডিং জেনারেশন (Keras/TensorFlow)
            embedding = self.rec_model.predict(input_tensor, verbose=0)[0] 
            
            # 5. ম্যানুয়াল L2 নরম্যালাইজেশন (নিরাপত্তার জন্য)
            norm = np.linalg.norm(embedding)
            if norm > 1e-6:
                embedding = embedding / norm
            else:
                embedding = np.zeros_like(embedding, dtype=np.float32)
            
            return embedding # (128,) L2-নরম্যালাইজড numpy array

        except Exception as e:
            print(f"❌ Error processing image pixels: {e}")
            return None
            
    # get_embedding ফাংশনটি image_path থেকে PIL.Image লোড করে get_embedding_from_pixels কল করবে
    def get_embedding(self, image_path):
        """Image path থেকে embedding generate করে।"""
        try:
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

# --- EXAMPLE USAGE (উদাহরণ ব্যবহার) ---
if __name__ == '__main__':
    # ... (আগের মতো)
    print("\nInitialization test complete. DLib/OpenCV Embedder class is ready.")
    
    # এখন আপনি সরাসরি CV2 ফ্রেম ব্যবহার করতে পারেন:
    # embedder = FaceEmbedder()
    # cv2_frame = # আপনার ক্যামেরা থেকে নেওয়া NumPy অ্যারে
    # embedding = embedder.get_embedding_from_pixels(cv2_frame)