import pandas as pd
from firebase_service import firebase_service
import os

def migrate_csv_to_firestore(csv_path="../data/flood_data.csv"):
    if not os.path.exists(csv_path):
        print(f"❌ Error: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip().str.lower()
    
    # Ensure ward_id is a string
    df["ward_id"] = df["ward_id"].astype(str)

    print(f"🚀 Starting migration of {len(df)} records into Firestore...")
    
    success_count = 0
    for _, row in df.iterrows():
        ward_data = row.to_dict()
        ward_id = ward_data.get("ward_id")
        
        if firebase_service.update_ward(ward_id, ward_data):
            success_count += 1
            if success_count % 5 == 0:
                print(f"✅ Progress: {success_count}/{len(df)} synced.")
        else:
            print(f"⚠️ Failed to sync ward: {ward_id}. Is Firebase service account key provided?")
            break

    print(f"🎉 Migration complete. Successful: {success_count}")

if __name__ == "__main__":
    migrate_csv_to_firestore()
