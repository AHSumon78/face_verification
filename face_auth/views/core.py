import numpy as np
import faiss                   # Faiss লাইব্রেরি
from ..models import Person
from ..face_verifier import FaceVerifier
import traceback               # এরর ট্রেস করার জন্য

# --- ইন-মেমোরি ক্যাশিং ---
CACHED_EMBEDDINGS = None
CACHED_PERSONS = None
verifier = None
FAISS_INDEX = None             # Faiss ইনডেক্সের জন্য গ্লোবাল ভেরিয়েবল

def load_embeddings_into_cache():
    """
    ডাটাবেস থেকে সমস্ত embedding লোড করে, ক্যাশ করে এবং একটি 
    দ্রুতগতির "IndexIVFFlat" Faiss ইনডেক্স তৈরি করে (বড় ডেটাসেটের জন্য)।
    """
    global CACHED_EMBEDDINGS, CACHED_PERSONS, FAISS_INDEX
    print("\n[CACHE] Refreshing embeddings cache from database...")
    
    people_with_embeddings = Person.objects.filter(face_embedding__isnull=False).order_by('student_id')
    
    if not people_with_embeddings.exists():
        print("[CACHE] No embeddings found. Cache is empty.")
        CACHED_EMBEDDINGS = np.array([])
        CACHED_PERSONS = []
        FAISS_INDEX = None
        return

    stored_embeddings = []
    persons_list = []
    for person in people_with_embeddings:
        # নিশ্চিত করুন ডেটা float32 টাইপেই লোড হচ্ছে
        stored_embeddings.append(np.frombuffer(person.face_embedding, dtype=np.float32))
        persons_list.append(person)

    CACHED_EMBEDDINGS = np.array(stored_embeddings)
    CACHED_PERSONS = persons_list
    total_embeddings = len(CACHED_PERSONS)
    print(f"[CACHE] Successfully loaded {total_embeddings} embeddings.")

    # --- প্রোডাকশন-গ্রেড Faiss ইনডেক্স তৈরির লজিক (IndexIVFFlat) ---
    try:
        # (১) ডেটা থেকে আসল ডাইমেনশন বের করা (যেমন: 512)
        actual_dimension = CACHED_EMBEDDINGS.shape[1]
        
        # (২) আমরা কয়টি গ্রুপ (ক্লাস্টার) চাই তা ঠিক করা
        # রুল: মোট ডেটার সংখ্যার বর্গমূল (Square Root) ভালো কাজ করে
        # ৬ লক্ষ ডেটার জন্য sqrt(600000) ≈ 774
        # আমরা ১০২৪টি ক্লাস্টার দিয়ে শুরু করতে পারি
        nlist = min(1024, max(4, int(np.sqrt(total_embeddings)))) 
        
        print(f"[Faiss] Building ADVANCED index (Dimension: {actual_dimension}, Clusters: {nlist})...")

        # (৩) গ্রুপগুলোকে চেনার জন্য একটি "কোয়ান্টাইজার" তৈরি করা
        quantizer = faiss.IndexFlatL2(actual_dimension)
        
        # (৪) মূল "গ্রুপ-ভিত্তিক" ইনডেক্স তৈরি করা
        index = faiss.IndexIVFFlat(quantizer, actual_dimension, nlist, faiss.METRIC_L2)
        
        # (৫) (গুরুত্বপূর্ণ) ইনডেক্সটিকে "ট্রেইন" করা
        # এটি ডেটা দেখে শেখে যে গ্রুপগুলো (ক্লাস্টার) কোথায় হবে
        # এটি Faiss-এর সবচেয়ে গুরুত্বপূর্ণ ধাপ
        if not index.is_trained:
            print(f"[Faiss] Training index with {total_embeddings} vectors...")
            index.train(CACHED_EMBEDDINGS)
            print("[Faiss] Training complete.")
        
        # (৬) ডেটা যোগ করা
        index.add(CACHED_EMBEDDINGS)
        
        # (৭) (অপ্টিমাইজেশন) সার্চ করার সময় কয়টি গ্রুপ খুঁজবে তা বলা
        # nprobe = 1 মানে শুধু সবচেয়ে কাছের ১টি গ্রুপে খোঁজা (দ্রুত, কিন্তু কম সঠিক)
        # nprobe = 10 মানে সবচেয়ে কাছের ১০টি গ্রুপে খোঁজা (একটু ধীর, কিন্তু বেশি সঠিক)
        index.nprobe = 10  
        
        FAISS_INDEX = index
        print(f"[Faiss] Advanced Faiss index is ready (nlist={nlist}, nprobe={index.nprobe}).")
    
    except Exception as e:
        print(f"--- CRITICAL ERROR: Could not build Faiss index: {e} ---")
        traceback.print_exc()
        FAISS_INDEX = None
    # --- Faiss লজিক শেষ ---


# --- FaceVerifier ইনিশিয়ালাইজেশন (অপরিবর্তিত) ---
try:
    verifier = FaceVerifier(threshold=1.15)
    # এই ফাংশনটি এখন প্রোডাকশন-গ্রেড Faiss ইনডেক্সও লোড করবে
    load_embeddings_into_cache() 
except Exception as e:
    print(f"--- CRITICAL ERROR: Could not initialize FaceVerifier or Cache: {e} ---")
    verifier = None