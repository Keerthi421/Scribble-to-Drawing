import os
import cv2
import numpy as np
import mediapipe as mp
import pickle
import base64
from PIL import Image
from io import BytesIO
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import logging
import math

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AirDrawingSystem:
    def __init__(self):
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Drawing state
        self.drawing_points = []
        self.is_drawing = False
        self.last_finger_position = None
        
        # Shape matching
        self.image_database = []
        self.shape_features = []
        
        # Load or create image database
        self.setup_image_database()
        
    def setup_image_database(self):
        """Initialize the image database and Faiss index for shape matching"""
        try:
            # Create sample gallery directory if it doesn't exist
            os.makedirs('static/gallery', exist_ok=True)
            
            # Load existing database if available
            if os.path.exists('shape_database.pkl'):
                with open('shape_database.pkl', 'rb') as f:
                    data = pickle.load(f)
                    self.image_database = data['images']
                    self.shape_features = data['features']
                    
                # Load features for matching
                if self.shape_features:
                    logger.info(f"Loaded {len(self.image_database)} images from database")
            else:
                # Create empty database
                self.create_sample_database()
                
        except Exception as e:
            logger.error(f"Error setting up image database: {e}")
            self.create_sample_database()
    
    def create_sample_database(self):
        """Create a sample database with basic shapes"""
        logger.info("Creating sample shape database...")
        
        # Generate simple shape images for demonstration
        shapes = {
            'circle': self.generate_circle_image(),
            'triangle': self.generate_triangle_image(),
            'square': self.generate_square_image(),
            'heart': self.generate_heart_image(),
            'star': self.generate_star_image()
        }
        
        self.image_database = []
        self.shape_features = []
        
        for name, img in shapes.items():
            # Save image to gallery
            img_path = f'static/gallery/{name}.png'
            cv2.imwrite(img_path, img)
            
            # Extract features
            features = self.extract_hu_moments(img)
            if features is not None:
                self.image_database.append({
                    'name': name,
                    'path': img_path,
                    'image': img
                })
                self.shape_features.append(features)
        
        # Save database
        if self.shape_features:
            with open('shape_database.pkl', 'wb') as f:
                pickle.dump({
                    'images': self.image_database,
                    'features': self.shape_features
                }, f)
                
        logger.info(f"Created database with {len(self.image_database)} sample shapes")
    
    def generate_circle_image(self):
        """Generate a circle image"""
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        cv2.circle(img, (100, 100), 80, (255, 255, 255), -1)
        return img
    
    def generate_triangle_image(self):
        """Generate a triangle image"""
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        points = np.array([[100, 30], [40, 160], [160, 160]], np.int32)
        cv2.fillPoly(img, [points], (255, 255, 255))
        return img
    
    def generate_square_image(self):
        """Generate a square image"""
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        cv2.rectangle(img, (50, 50), (150, 150), (255, 255, 255), -1)
        return img
    
    def generate_heart_image(self):
        """Generate a heart image"""
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        # Create heart shape using mathematical equation
        for x in range(200):
            for y in range(200):
                # Normalize coordinates to [-1, 1]
                nx = (x - 100) / 50
                ny = -(y - 100) / 50
                
                # Heart equation: (x^2 + y^2 - 1)^3 - x^2*y^3 <= 0
                if (nx*nx + ny*ny - 1)**3 - nx*nx*ny*ny*ny <= 0:
                    img[y, x] = (255, 255, 255)
        return img
    
    def generate_star_image(self):
        """Generate a star image"""
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        center = (100, 100)
        outer_radius = 80
        inner_radius = 40
        
        # Create 5-pointed star
        points = []
        for i in range(10):
            angle = i * np.pi / 5
            if i % 2 == 0:
                radius = outer_radius
            else:
                radius = inner_radius
            x = int(center[0] + radius * np.cos(angle - np.pi/2))
            y = int(center[1] + radius * np.sin(angle - np.pi/2))
            points.append([x, y])
        
        points = np.array(points, np.int32)
        cv2.fillPoly(img, [points], (255, 255, 255))
        return img
    
    def extract_hu_moments(self, image):
        """Extract Hu moments from an image for shape matching"""
        try:
            # Convert to grayscale if needed
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            # Find contours
            contours, _ = cv2.findContours(gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return None
            
            # Use the largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Calculate moments
            moments = cv2.moments(largest_contour)
            
            # Calculate Hu moments
            hu_moments = cv2.HuMoments(moments)
            
            # Log transform for better matching
            hu_moments = -np.sign(hu_moments) * np.log10(np.abs(hu_moments) + 1e-10)
            
            return hu_moments.flatten()
            
        except Exception as e:
            logger.error(f"Error extracting Hu moments: {e}")
            return None
    
    def process_hand_landmarks(self, image, landmarks):
        """Process hand landmarks to detect air drawing"""
        h, w = image.shape[:2]
        
        # Get finger tip positions
        index_finger_tip = landmarks[8]
        middle_finger_tip = landmarks[12]
        ring_finger_tip = landmarks[16]
        pinky_tip = landmarks[20]
        
        # Convert to pixel coordinates
        index_pos = (int(index_finger_tip.x * w), int(index_finger_tip.y * h))
        middle_pos = (int(middle_finger_tip.x * w), int(middle_finger_tip.y * h))
        
        # Check if index finger is extended (drawing gesture)
        index_mcp = landmarks[5]  # Index MCP joint
        middle_mcp = landmarks[9]  # Middle MCP joint
        
        # Simple gesture detection: index up, others down
        index_extended = index_finger_tip.y < index_mcp.y
        middle_folded = middle_finger_tip.y > middle_mcp.y
        
        if index_extended and middle_folded:
            # Drawing gesture detected
            if not self.is_drawing:
                self.is_drawing = True
                self.drawing_points = []
            
            # Add point to drawing
            self.drawing_points.append(index_pos)
            self.last_finger_position = index_pos
            
        else:
            # Stop drawing
            self.is_drawing = False
        
        return self.is_drawing, index_pos
    
    def create_drawing_image(self):
        """Create an image from the drawing points"""
        if len(self.drawing_points) < 10:
            return None
        
        # Create canvas
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Draw the path
        for i in range(1, len(self.drawing_points)):
            cv2.line(canvas, self.drawing_points[i-1], self.drawing_points[i], (255, 255, 255), 3)
        
        return canvas
    
    def find_best_match(self, drawn_image):
        """Find the best matching image from the database using simple distance comparison"""
        if drawn_image is None or not self.shape_features:
            return None
        
        # Extract features from drawn image
        drawn_features = self.extract_hu_moments(drawn_image)
        if drawn_features is None:
            return None
        
        # Find best match using simple distance comparison
        best_distance = float('inf')
        best_match_idx = -1
        
        for i, stored_features in enumerate(self.shape_features):
            # Calculate Euclidean distance between feature vectors
            distance = np.linalg.norm(drawn_features - stored_features)
            if distance < best_distance:
                best_distance = distance
                best_match_idx = i
        
        if best_match_idx >= 0:
            confidence = 1.0 / (1.0 + best_distance)  # Convert distance to confidence
            
            return {
                'match': self.image_database[best_match_idx],
                'confidence': confidence,
                'distance': best_distance
            }
        
        return None

# Initialize the system
air_drawing_system = AirDrawingSystem()

# Flask app
app = Flask(__name__)
CORS(app)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process_frame', methods=['POST'])
def process_frame():
    try:
        # Get image data from request
        data = request.json
        image_data = data['image']
        
        # Decode base64 image
        header, encoded = image_data.split(',', 1)
        image_bytes = base64.b64decode(encoded)
        image = Image.open(BytesIO(image_bytes))
        image_np = np.array(image)
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        
        # Process with MediaPipe
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        results = air_drawing_system.hands.process(image_rgb)
        
        response_data = {
            'drawing': False,
            'match': None,
            'drawing_complete': False
        }
        
        if results.multi_hand_landmarks:
            landmarks = results.multi_hand_landmarks[0].landmark
            is_drawing, finger_pos = air_drawing_system.process_hand_landmarks(image_bgr, landmarks)
            
            response_data['drawing'] = is_drawing
            response_data['finger_position'] = finger_pos
            
            # Check if drawing is complete (stopped drawing with enough points)
            if not is_drawing and len(air_drawing_system.drawing_points) > 50:
                # Create drawing image and find match
                drawn_image = air_drawing_system.create_drawing_image()
                match_result = air_drawing_system.find_best_match(drawn_image)
                
                if match_result and match_result['confidence'] > 0.3:
                    response_data['match'] = {
                        'name': match_result['match']['name'],
                        'path': match_result['match']['path'],
                        'confidence': float(match_result['confidence'])
                    }
                    response_data['drawing_complete'] = True
                
                # Clear drawing points after processing
                air_drawing_system.drawing_points = []
        
        return jsonify(response_data)
        
    except Exception as e:
        logger.error(f"Error processing frame: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/reset_drawing', methods=['POST'])
def reset_drawing():
    """Reset the current drawing"""
    air_drawing_system.drawing_points = []
    air_drawing_system.is_drawing = False
    return jsonify({'status': 'reset'})

@app.route('/gallery')
def get_gallery():
    """Get all images in the gallery"""
    gallery_images = []
    for item in air_drawing_system.image_database:
        gallery_images.append({
            'name': item['name'],
            'path': item['path']
        })
    return jsonify(gallery_images)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)

