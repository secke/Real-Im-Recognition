import os
import torch
import numpy as np
import cv2
from PIL import Image
import streamlit as st

from facenet_pytorch import MTCNN, InceptionResnetV1

class FaceRecognitionApp:
    def __init__(self, known_faces_dir):
        """
        Initialize face recognition application
        
        Args:
            known_faces_dir (str): Directory containing known face images
        """
        # Device configuration
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        
        # Initialize face detection and recognition models
        self.mtcnn = MTCNN(
            image_size=160, margin=0, min_face_size=20,
            thresholds=[0.6, 0.7, 0.7], factor=0.709, post_process=True,
            device=self.device
        )
        
        # Load pre-trained face recognition model
        self.resnet = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)
        
        # Load known faces
        self.known_face_encodings = []
        self.known_face_names = []
        self.load_known_faces(known_faces_dir)

    def load_known_faces(self, known_faces_dir):
        """
        Load known faces from a directory
        
        Args:
            known_faces_dir (str): Directory containing known face images
        """
        for person_name in os.listdir(known_faces_dir):
            person_dir = os.path.join(known_faces_dir, person_name)
            
            if not os.path.isdir(person_dir):
                continue
            
            for filename in os.listdir(person_dir):
                # Support various image formats
                if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_path = os.path.join(person_dir, filename)
                    
                    # Load and detect faces
                    try:
                        face_encoding = self.get_face_encoding(image_path)
                        if face_encoding is not None:
                            self.known_face_encodings.append(face_encoding)
                            self.known_face_names.append(person_name)
                    except Exception as e:
                        print(f"Error processing {image_path}: {e}")

    def get_face_encoding(self, image_path):
        """
        Get face encoding for a given image
        
        Args:
            image_path (str): Path to the image file
        
        Returns:
            torch.Tensor: Face encoding or None if no face detected
        """
        # Load image
        img = Image.open(image_path)
        
        # Detect face
        face = self.mtcnn(img)
        
        if face is not None:
            # Get face embedding
            with torch.no_grad():
                embedding = self.resnet(face.unsqueeze(0).to(self.device)).squeeze()
                return embedding.cpu().numpy()
        
        return None

    def recognize_faces(self, frame):
        """
        Recognize faces in a given frame
        
        Args:
            frame (numpy.ndarray): Input image frame
        
        Returns:
            numpy.ndarray: Frame with recognized faces annotated
        """
        try:

            # Convert frame to RGB (OpenCV uses BGR)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect faces
            boxes, _ = self.mtcnn.detect(rgb_frame)
            
            if boxes is not None:
                for box in boxes:
                    # Extract face
                    x1, y1, x2, y2 = [int(b) for b in box]
                    face_img = rgb_frame[y1:y2, x1:x2]
                    
                    # Get face encoding
                    pil_face = Image.fromarray(face_img)
                    face = self.mtcnn(pil_face)
                    
                    if face is not None:
                        # Get embedding
                        with torch.no_grad():
                            embedding = self.resnet(face.unsqueeze(0).to(self.device)).squeeze()
                            embedding = embedding.cpu().numpy()
                        
                        # Find best match
                        name = self.find_best_match(embedding)
                        
                        # Draw rectangle and name
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frame, name, (x1, y1-10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, 
                                    (0, 255, 0), 2)
            
        except Exception as e:
            print(f"Error in face recognition: {e}")
        
        return frame

    def find_best_match(self, face_encoding, threshold=1.0):
        """
        Find best match for a given face encoding
        
        Args:
            face_encoding (numpy.ndarray): Face embedding to match
            threshold (float): Matching threshold
        
        Returns:
            str: Name of the best matching person
        """
        if not self.known_face_encodings:
            return "Unknown"
        
        # Calculate distances
        distances = [self.cosine_distance(face_encoding, known_encoding) 
                     for known_encoding in self.known_face_encodings]
        
        # Find minimum distance
        min_distance = min(distances)
        best_match_index = distances.index(min_distance)
        
        # Return name if within threshold
        return (self.known_face_names[best_match_index] 
                if min_distance < threshold else "Unknown")

    @staticmethod
    def cosine_distance(embedding1, embedding2):
        """
        Calculate cosine distance between two embeddings
        
        Args:
            embedding1 (numpy.ndarray): First face embedding
            embedding2 (numpy.ndarray): Second face embedding
        
        Returns:
            float: Cosine distance
        """
        return 1 - np.dot(embedding1, embedding2) / (
            np.linalg.norm(embedding1) * np.linalg.norm(embedding2)
        )

def main():
    st.title('ESEKUS Face Recognition App')
    
    # Sidebar for configuration
    st.sidebar.header('Face Recognition Settings')
    
    # Directory for known faces
    KNOWN_FACES_DIR = './Students_Images'
    
    # Ensure known faces directory exists
    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
    
    # Initialize face recognition app
    try:
        face_app = FaceRecognitionApp(KNOWN_FACES_DIR)
        st.sidebar.info(f'Loaded {len(face_app.known_face_names)} known faces')
    except Exception as e:
        st.error(f"Error initializing face recognition: {e}")
        return
    
    # Camera input
    run = st.checkbox('Run Face Recognition')
    
    # Camera input
    frame_window = st.image([])
    camera = cv2.VideoCapture(0)
    
    while run:
        # Read frame from camera
        ret, frame = camera.read()
        if not ret:
            st.error('Failed to capture frame')
            break
        
        # Recognize faces
        annotated_frame = face_app.recognize_faces(frame)
        
        # Display the frame
        frame_window.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB))
    
    else:
        st.write('Stopped')
    
    # Release camera when done
    camera.release()

if __name__ == '__main__':
    main()
    # camera.release()

