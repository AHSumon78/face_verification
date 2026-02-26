import tensorflow as tf
import numpy as np
from .face_embedder.faceEmbedder import FaceEmbedder
class FaceVerifier: 
    
   
    def __init__(self,threshold=0.53):
        self.embedder = FaceEmbedder()
       
        self.threshold = threshold



    def get_embedding_from_pixels(self, image_pixels):
       
        return self.embedder.get_embedding_from_pixels(image_pixels)

    def get_embedding_from_path(self, image_path):
        """একটি ছবির পাথ থেকে embedding ভেক্টর তৈরি করে।"""
        try:
            return self.embedder.get_embedding(image_path)
        except FileNotFoundError: 
            print(f"Error: Image not found at {image_path}")
            return None

    def verify_with_embedding(self, image_pixels, stored_embedding):
        """একটি নতুন ছবিকে (pixels) ডাটাবেসের একটি embedding-এর সাথে তুলনা করে।"""
        new_embedding = self.get_embedding_from_pixels(image_pixels)
        if new_embedding is None:
            return False
            
        distance = np.linalg.norm(new_embedding - stored_embedding)
        return distance < self.threshold

