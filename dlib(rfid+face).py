import cv2
import os
import numpy as np
import sqlite3
import pickle
import serial
import serial.tools.list_ports
import time
import dlib
from datetime import datetime
import shutil

class RFIDReader:
    def __init__(self, baudrate=9600):
        self.baudrate = baudrate
        self.serial_connection = None

    def connect(self):
        if self.serial_connection and self.serial_connection.is_open:
            return True
        
        ports = serial.tools.list_ports.comports()
        for port in ports:
            if any(k in port.description.lower() for k in ['arduino', 'ch340', 'cp210', 'ftdi']):
                try:
                    self.serial_connection = serial.Serial(port.device, self.baudrate, timeout=2)
                    time.sleep(2)
                    print(f"✓ Connected to Arduino on {port.device}")
                    return True
                except:
                    pass
        return False

    def scan_card(self, timeout=10):
        if not self.serial_connection or not self.serial_connection.is_open:
            return None
        
        if self.serial_connection.in_waiting > 0:
            self.serial_connection.read_all()
        
        self.serial_connection.write(b'SCAN\n')
        start = time.time()
        
        while time.time() - start < timeout:
            if self.serial_connection.in_waiting > 0:
                try:
                    line = self.serial_connection.readline().decode('utf-8', errors='ignore').strip()
                    if line.startswith("UID_HEX:"):
                        uid = line[8:].strip().replace(" ", "").upper()
                        if all(c in '0123456789ABCDEF' for c in uid):
                            return uid
                    elif 6 <= len(line) <= 20 and all(c in '0123456789ABCDEFabcdef' for c in line):
                        return line.upper()
                except:
                    pass
            time.sleep(0.01)
        return None

    def disconnect(self):
        if self.serial_connection and self.serial_connection.is_open:
            self.serial_connection.close()

class AttendanceSystem:
    def __init__(self, db="attendance.db", dataset="faces", encodings="encodings.pkl"):
        self.db = db
        self.dataset = dataset
        self.encodings_file = encodings
        
        # Initialize dlib models
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
        self.face_encoder = dlib.face_recognition_model_v1("dlib_face_recognition_resnet_model_v1.dat")
        
        self.rfid = RFIDReader()
        self.encodings = {}
        self.names = {}
        
        os.makedirs(dataset, exist_ok=True)
        self._init_db()
        self._load_encodings()

    def _init_db(self):
        conn = sqlite3.connect(self.db)
        cursor = conn.cursor()
        cursor.execute('''CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            rfid_uid TEXT UNIQUE,
            registration_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
        cursor.execute('''CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            name TEXT NOT NULL,
            check_in_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            rfid_status TEXT,
            face_status TEXT,
            confidence REAL,
            scanned_rfid TEXT,
            FOREIGN KEY (student_id) REFERENCES users (student_id) ON DELETE CASCADE)''')
        conn.commit()
        conn.close()

    def _load_encodings(self):
        if os.path.exists(self.encodings_file):
            with open(self.encodings_file, 'rb') as f:
                data = pickle.load(f)
                self.encodings = data.get('encodings', {})
                self.names = data.get('names', {})

    def _save_encodings(self):
        with open(self.encodings_file, 'wb') as f:
            pickle.dump({'encodings': self.encodings, 'names': self.names}, f)

    def _get_face_encoding(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = self.detector(rgb, 1)
        if len(faces) == 0:
            return None
        
        shape = self.predictor(rgb, faces[0])
        encoding = np.array(self.face_encoder.compute_face_descriptor(rgb, shape))
        return encoding

    def register_user(self):
        print("\n=== New User Registration ===")
        student_id = input("Student ID: ").strip().upper()
        name = input("Name: ").strip()
        
        if not student_id or not name:
            print("Invalid input!")
            return

        # RFID Scan
        rfid_uid = None
        if self.rfid.connect():
            print("Place RFID card...")
            rfid_uid = self.rfid.scan_card()
            self.rfid.disconnect()
            if rfid_uid:
                print(f"✓ RFID: {rfid_uid}")

        # Face Capture
        print("Capturing faces (press 'q' to stop)...")
        cap = cv2.VideoCapture(0)
        encodings_list = []
        count = 0
        
        while count < 100:
            ret, frame = cap.read()
            if not ret:
                break
            
            encoding = self._get_face_encoding(frame)
            if encoding is not None:
                encodings_list.append(encoding)
                count += 1
                cv2.putText(frame, f"Captured: {count}/100", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow('Registration', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        if len(encodings_list) < 10:
            print("Not enough face samples!")
            return
        
        avg_encoding = np.mean(encodings_list, axis=0)
        self.encodings[student_id] = avg_encoding
        self.names[student_id] = name
        self._save_encodings()
        
        conn = sqlite3.connect(self.db)
        cursor = conn.cursor()
        cursor.execute('INSERT OR REPLACE INTO users (student_id, name, rfid_uid) VALUES (?, ?, ?)',
                      (student_id, name, rfid_uid))
        conn.commit()
        conn.close()
        
        print(f"✓ User {name} registered successfully!")

    def mark_attendance_auto(self):
        """Automatic attendance: RFID first, then auto face verification"""
        print("\n=== Automatic Attendance System ===")
        print("Step 1: RFID scan → Step 2: Auto face verification")
        
        # Connect RFID reader
        if not self.rfid.connect():
            print("❌ RFID reader not connected. Cannot proceed.")
            return
        
        print("\n✓ RFID reader connected. Ready for attendance marking.")
        print("Press Ctrl+C to stop the system.\n")
        
        last_marked_rfid = None
        last_marked_time = 0
        DEBOUNCE_SECONDS = 10
        
        try:
            while True:
                print("-" * 60)
                print("Waiting for RFID card scan...")
                
                # Step 1: Wait for RFID scan
                scanned_rfid = None
                while scanned_rfid is None:
                    scanned_rfid = self.rfid.scan_card(timeout=0.5)
                    time.sleep(0.1)
                
                # Check debounce
                current_time = time.time()
                if scanned_rfid == last_marked_rfid and (current_time - last_marked_time) < DEBOUNCE_SECONDS:
                    print(f"⚠️  Card {scanned_rfid} was just scanned. Please wait {DEBOUNCE_SECONDS}s between scans.")
                    time.sleep(2)
                    continue
                
                print(f"✓ RFID Scanned: {scanned_rfid}")
                
                # Check if RFID is registered
                conn = sqlite3.connect(self.db)
                cursor = conn.cursor()
                cursor.execute('SELECT student_id, name FROM users WHERE rfid_uid = ?', (scanned_rfid,))
                user_data = cursor.fetchone()
                conn.close()
                
                if not user_data:
                    print(f"❌ RFID {scanned_rfid} not registered in system!")
                    print("   Please register this user first.\n")
                    time.sleep(2)
                    continue
                
                expected_student_id, expected_name = user_data
                print(f"   Expected user: {expected_name} (ID: {expected_student_id})")
                
                # Step 2: Automatic face verification
                print("\n🎥 Starting automatic face verification...")
                print("   Please look at the camera (5 second timeout)")
                
                face_verified = False
                face_confidence = 0
                verified_student_id = None
                
                cap = cv2.VideoCapture(0)
                if not cap.isOpened():
                    print("❌ Cannot open camera!")
                    continue
                
                face_start_time = time.time()
                face_timeout = 5  # 5 seconds to verify face
                
                while (time.time() - face_start_time) < face_timeout:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    display_frame = frame.copy()
                    encoding = self._get_face_encoding(frame)
                    
                    if encoding is not None and len(self.encodings) > 0:
                        # Compare with all stored encodings
                        distances = {}
                        for sid, stored_enc in self.encodings.items():
                            dist = np.linalg.norm(stored_enc - encoding)
                            distances[sid] = dist
                        
                        best_match = min(distances, key=distances.get)
                        best_dist = distances[best_match]
                        
                        if best_dist < 0.6:  # Face recognized
                            verified_student_id = best_match
                            face_confidence = (1 - best_dist) * 100
                            
                            # Check if face matches RFID
                            if verified_student_id == expected_student_id:
                                color = (0, 255, 0)  # Green - match
                                status_text = "MATCH!"
                                face_verified = True
                            else:
                                color = (0, 0, 255)  # Red - mismatch
                                status_text = "MISMATCH!"
                            
                            cv2.putText(display_frame, f"{self.names[verified_student_id]}", 
                                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                            cv2.putText(display_frame, f"Confidence: {face_confidence:.1f}%", 
                                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                            cv2.putText(display_frame, status_text, 
                                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                            
                            if face_verified:
                                cv2.imshow('Face Verification', display_frame)
                                cv2.waitKey(1000)  # Show success for 1 second
                                break
                        else:
                            cv2.putText(display_frame, "Face not recognized", 
                                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    else:
                        cv2.putText(display_frame, "No face detected", 
                                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                    
                    remaining = face_timeout - (time.time() - face_start_time)
                    cv2.putText(display_frame, f"Time: {remaining:.1f}s", 
                               (10, display_frame.shape[0] - 20), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    
                    cv2.imshow('Face Verification', display_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                cap.release()
                cv2.destroyAllWindows()
                
                # Step 3: Mark attendance based on results
                if face_verified:
                    conn = sqlite3.connect(self.db)
                    cursor = conn.cursor()
                    cursor.execute('''INSERT INTO attendance 
                        (student_id, name, rfid_status, face_status, confidence, scanned_rfid) 
                        VALUES (?, ?, ?, ?, ?, ?)''',
                        (expected_student_id, expected_name, "matched", "matched", 
                         face_confidence, scanned_rfid))
                    conn.commit()
                    conn.close()
                    
                    print(f"\n✅ ATTENDANCE MARKED!")
                    print(f"   Name: {expected_name}")
                    print(f"   ID: {expected_student_id}")
                    print(f"   RFID: Matched")
                    print(f"   Face: Matched ({face_confidence:.1f}% confidence)")
                    print(f"   Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    
                    last_marked_rfid = scanned_rfid
                    last_marked_time = time.time()
                    
                elif verified_student_id and verified_student_id != expected_student_id:
                    # Face-RFID mismatch
                    conn = sqlite3.connect(self.db)
                    cursor = conn.cursor()
                    cursor.execute('''INSERT INTO attendance 
                        (student_id, name, rfid_status, face_status, confidence, scanned_rfid) 
                        VALUES (?, ?, ?, ?, ?, ?)''',
                        (expected_student_id, expected_name, "matched", "mismatched", 
                         face_confidence, scanned_rfid))
                    conn.commit()
                    conn.close()
                    
                    print(f"\n⚠️  ATTENDANCE MARKED WITH WARNING!")
                    print(f"   Expected: {expected_name} (ID: {expected_student_id})")
                    print(f"   Face detected: {self.names[verified_student_id]} (ID: {verified_student_id})")
                    print(f"   Status: RFID-Face MISMATCH!\n")
                else:
                    # No face detected or recognized
                    conn = sqlite3.connect(self.db)
                    cursor = conn.cursor()
                    cursor.execute('''INSERT INTO attendance 
                        (student_id, name, rfid_status, face_status, confidence, scanned_rfid) 
                        VALUES (?, ?, ?, ?, ?, ?)''',
                        (expected_student_id, expected_name, "matched", "failed", 
                         0, scanned_rfid))
                    conn.commit()
                    conn.close()
                    
                    print(f"\n⚠️  RFID ONLY ATTENDANCE (Face verification failed)")
                    print(f"   Name: {expected_name}")
                    print(f"   ID: {expected_student_id}")
                    print(f"   RFID: Matched")
                    print(f"   Face: Failed to verify\n")
                
                time.sleep(1)
                
        except KeyboardInterrupt:
            print("\n\n🛑 Attendance system stopped by user.")
        finally:
            self.rfid.disconnect()
            cv2.destroyAllWindows()

    def view_attendance(self):
        print("\n=== Attendance Records ===")
        conn = sqlite3.connect(self.db)
        cursor = conn.cursor()
        cursor.execute('SELECT student_id, name, check_in_time, rfid_status, face_status, confidence FROM attendance ORDER BY check_in_time DESC LIMIT 20')
        records = cursor.fetchall()
        conn.close()
        
        if not records:
            print("No records found.")
            return
        
        print(f"\n{'ID':<10} {'Name':<20} {'Time':<20} {'RFID':<10} {'Face':<12} {'Conf':<8}")
        print("-" * 90)
        for rec in records:
            conf = f"{rec[5]:.1f}%" if rec[5] else "N/A"
            print(f"{rec[0]:<10} {rec[1]:<20} {rec[2]:<20} {rec[3]:<10} {rec[4]:<12} {conf:<8}")

    def list_users(self):
        print("\n=== Registered Users ===")
        conn = sqlite3.connect(self.db)
        cursor = conn.cursor()
        cursor.execute('SELECT student_id, name, rfid_uid FROM users')
        users = cursor.fetchall()
        conn.close()
        
        for user in users:
            rfid = user[2] if user[2] else "N/A"
            print(f"{user[0]:<10} {user[1]:<20} RFID: {rfid}")

    def delete_user(self):
        student_id = input("Student ID to delete: ").strip().upper()
        confirm = input(f"Delete {student_id}? (y/n): ").lower()
        
        if confirm == 'y':
            conn = sqlite3.connect(self.db)
            cursor = conn.cursor()
            cursor.execute('DELETE FROM users WHERE student_id = ?', (student_id,))
            conn.commit()
            conn.close()
            
            if student_id in self.encodings:
                del self.encodings[student_id]
                del self.names[student_id]
                self._save_encodings()
            
            print(f"✓ User {student_id} deleted")

    def menu(self):
        while True:
            print("\n" + "=" * 60)
            print("   AUTOMATIC ATTENDANCE SYSTEM")
            print("=" * 60)
            print("1. Register User (RFID + Face)")
            print("2. Start Automatic Attendance (RFID → Face)")
            print("3. View Attendance Records")
            print("4. List Users")
            print("5. Delete User")
            print("6. Exit")
            print("=" * 60)
            
            choice = input("Choice: ").strip()
            
            if choice == '1':
                self.register_user()
            elif choice == '2':
                self.mark_attendance_auto()
            elif choice == '3':
                self.view_attendance()
            elif choice == '4':
                self.list_users()
            elif choice == '5':
                self.delete_user()
            elif choice == '6':
                print("Goodbye!")
                break

if __name__ == "__main__":
    system = AttendanceSystem()
    system.menu()