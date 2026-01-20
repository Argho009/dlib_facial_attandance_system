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
        
        while count < 100:  # Capture 100 samples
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
        
        # Average encodings
        avg_encoding = np.mean(encodings_list, axis=0)
        self.encodings[student_id] = avg_encoding
        self.names[student_id] = name
        self._save_encodings()
        
        # Save to DB
        conn = sqlite3.connect(self.db)
        cursor = conn.cursor()
        cursor.execute('INSERT OR REPLACE INTO users (student_id, name, rfid_uid) VALUES (?, ?, ?)',
                      (student_id, name, rfid_uid))
        conn.commit()
        conn.close()
        
        print(f"✓ User {name} registered successfully!")

    def mark_attendance(self):
        print("\n=== Attendance System ===")
        
        while True:
            start = input("\nStart face verification? (y/n/q): ").strip().lower()
            if start == 'q':
                break
            if start != 'y':
                continue
            
            cap = cv2.VideoCapture(0)
            rfid_conn = self.rfid.connect()
            verified_id = None
            verified_name = None
            confidence = 0
            
            print("Looking for faces (press 'q' to stop)...")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                encoding = self._get_face_encoding(frame)
                
                if encoding is not None and len(self.encodings) > 0:
                    # Compare with all stored encodings
                    distances = {}
                    for sid, stored_enc in self.encodings.items():
                        dist = np.linalg.norm(stored_enc - encoding)
                        distances[sid] = dist
                    
                    # Get best match
                    best_match = min(distances, key=distances.get)
                    best_dist = distances[best_match]
                    
                    # Threshold: 0.6 is typical for dlib face recognition
                    if best_dist < 0.6:
                        verified_id = best_match
                        verified_name = self.names[best_match]
                        confidence = (1 - best_dist) * 100
                        
                        cv2.putText(frame, f"{verified_name} ({confidence:.1f}%)", 
                                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                        cv2.imshow('Attendance', frame)
                        
                        cap.release()
                        cv2.destroyAllWindows()
                        
                        # RFID Verification
                        rfid_uid = None
                        rfid_status = "unavailable"
                        if rfid_conn:
                            response = input(f"Face verified: {verified_name}. RFID scan? (y/n): ").lower()
                            if response == 'y':
                                print("Place RFID card...")
                                rfid_uid = self.rfid.scan_card()
                                if rfid_uid:
                                    conn = sqlite3.connect(self.db)
                                    cursor = conn.cursor()
                                    cursor.execute('SELECT student_id FROM users WHERE rfid_uid = ?', (rfid_uid,))
                                    result = cursor.fetchone()
                                    conn.close()
                                    
                                    rfid_status = "matched" if result and result[0] == verified_id else "unmatched"
                                else:
                                    rfid_status = "failed"
                            else:
                                rfid_status = "declined"
                        
                        # Save attendance
                        conn = sqlite3.connect(self.db)
                        cursor = conn.cursor()
                        cursor.execute('''INSERT INTO attendance 
                            (student_id, name, rfid_status, face_status, confidence, scanned_rfid) 
                            VALUES (?, ?, ?, ?, ?, ?)''',
                            (verified_id, verified_name, rfid_status, "matched", confidence, rfid_uid))
                        conn.commit()
                        conn.close()
                        
                        print(f"✓ Attendance marked for {verified_name}")
                        break
                
                cv2.imshow('Attendance', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            cap.release()
            cv2.destroyAllWindows()
            if rfid_conn:
                self.rfid.disconnect()

    def view_attendance(self):
        print("\n=== Attendance Records ===")
        conn = sqlite3.connect(self.db)
        cursor = conn.cursor()
        cursor.execute('SELECT student_id, name, check_in_time, rfid_status, confidence FROM attendance ORDER BY check_in_time DESC')
        records = cursor.fetchall()
        conn.close()
        
        if not records:
            print("No records found.")
            return
        
        for rec in records:
            print(f"{rec[0]:<10} {rec[1]:<20} {rec[2]:<25} RFID:{rec[3]:<10} Conf:{rec[4]:.1f}%")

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
            print("\n--- Attendance System ---")
            print("1. Register User")
            print("2. Mark Attendance")
            print("3. View Attendance")
            print("4. List Users")
            print("5. Delete User")
            print("6. Exit")
            
            choice = input("Choice: ").strip()
            
            if choice == '1':
                self.register_user()
            elif choice == '2':
                self.mark_attendance()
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
    # Download required dlib models first:
    # shape_predictor_68_face_landmarks.dat
    # dlib_face_recognition_resnet_model_v1.dat
    system = AttendanceSystem()
    system.menu()