import os
import firebase_admin
from firebase_admin import credentials, firestore

class FirebaseService:
    _instance = None
    _db = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(FirebaseService, cls).__new__(cls)
            cls._instance._initialize()
        return cls._instance

    def _initialize(self):
        # Look for service account key in current directory
        key_path = os.path.join(os.path.dirname(__file__), "serviceAccountKey.json")
        
        if not os.path.exists(key_path):
            print("⚠️ Firebase Service Account Key NOT found. Falling back to local CSV.")
            self._db = None
            return

        try:
            if not firebase_admin._apps:
                cred = credentials.Certificate(key_path)
                firebase_admin.initialize_app(cred)
            self._db = firestore.client()
            print("✅ Firebase initialized successfully.")
        except Exception as e:
            print(f"❌ Firebase initialization failed: {e}")
            self._db = None

    def get_all_wards(self):
        if not self._db:
            return None
        try:
            wards_ref = self._db.collection("wards")
            docs = wards_ref.stream()
            return [doc.to_dict() for doc in docs]
        except Exception as e:
            print(f"Error fetching from Firestore: {e}")
            return None

    def update_ward(self, ward_id, data):
        if not self._db:
            return False
        try:
            self._db.collection("wards").document(str(ward_id)).set(data, merge=True)
            return True
        except Exception as e:
            print(f"Error updating Firestore: {e}")
            return False

# Export a single instance
firebase_service = FirebaseService()
