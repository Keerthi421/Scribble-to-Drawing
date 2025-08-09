import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
import pickle
import os
from PIL import Image
import tempfile
import base64
import math

# Configure Streamlit page
st.set_page_config(
    page_title="Air Drawing to Reality",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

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
        """Initialize the image database for shape matching"""
        try:
            # Create sample gallery directory if it doesn't exist
            os.makedirs('gallery', exist_ok=True)
            
            # Load existing database if available
            if os.path.exists('shape_database.pkl'):
                with open('shape_database.pkl', 'rb') as f:
                    data = pickle.load(f)
                    self.image_database = data['images']
                    self.shape_features = data['features']
                    st.info(f"Loaded {len(self.image_database)} shapes from database")
            else:
                # Create sample database
                self.create_sample_database()
                
        except Exception as e:
            st.error(f"Error setting up image database: {e}")
            self.create_sample_database()
    
    def create_sample_database(self):
        """Create a sample database with basic shapes"""
        st.info("Creating sample shape database...")
        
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
            img_path = f'gallery/{name}.png'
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
                
        st.success(f"Created database with {len(self.image_database)} sample shapes")
    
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
            st.error(f"Error extracting Hu moments: {e}")
            return None
    
    def process_hand_landmarks(self, image, landmarks):
        """Process hand landmarks to detect air drawing"""
        h, w = image.shape[:2]
        
        # Get finger tip positions
        index_finger_tip = landmarks[8]
        middle_finger_tip = landmarks[12]
        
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
@st.cache_resource
def get_air_drawing_system():
    return AirDrawingSystem()

def main():
    st.title("✨ Air Drawing to Reality")
    st.markdown("**Advanced real-time shape recognition with AI matching**")
    
    # Sidebar
    with st.sidebar:
        st.header("🎯 How to Use")
        st.markdown("""
        1. **Upload an image** or use your webcam
        2. **Point with your index finger** to draw shapes in the air
        3. **Make a fist** to stop drawing
        4. **See the AI match** your drawing to real shapes
        """)
        
        st.header("📊 Performance Stats")
        if 'frames_processed' not in st.session_state:
            st.session_state.frames_processed = 0
        if 'matches_found' not in st.session_state:
            st.session_state.matches_found = 0
            
        st.metric("Frames Processed", st.session_state.frames_processed)
        st.metric("Matches Found", st.session_state.matches_found)
    
    # Get the air drawing system
    air_drawing_system = get_air_drawing_system()
    
    # Main interface
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📷 Image Input")
        
        # Tab for different input methods
        tab1, tab2 = st.tabs(["Upload Image", "Camera"])
        
        with tab1:
            uploaded_file = st.file_uploader(
                "Upload an image to analyze",
                type=['png', 'jpg', 'jpeg'],
                help="Upload an image containing hand gestures or shapes"
            )
            
            if uploaded_file is not None:
                # Process uploaded image
                image = Image.open(uploaded_file)
                image_np = np.array(image)
                
                # Convert RGB to BGR for OpenCV
                if len(image_np.shape) == 3:
                    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
                else:
                    image_bgr = image_np
                
                # Display original image
                st.image(image, caption="Uploaded Image", use_column_width=True)
                
                # Process with MediaPipe
                if st.button("Analyze Image", type="primary"):
                    with st.spinner("Processing image..."):
                        process_image(air_drawing_system, image_bgr)
        
        with tab2:
            st.info("Camera functionality requires real-time processing. Use the upload option for now.")
            
            # Placeholder for camera input
            camera_input = st.camera_input("Take a picture")
            if camera_input is not None:
                image = Image.open(camera_input)
                image_np = np.array(image)
                image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
                
                if st.button("Analyze Camera Image", type="primary"):
                    with st.spinner("Processing camera image..."):
                        process_image(air_drawing_system, image_bgr)
    
    with col2:
        st.subheader("🎯 AI Match Result")
        
        if 'match_result' in st.session_state:
            result = st.session_state.match_result
            if result:
                # Display matched shape
                matched_image = Image.open(result['match']['path'])
                st.image(matched_image, caption=f"Matched: {result['match']['name'].title()}", width=200)
                
                # Display confidence
                confidence_percent = result['confidence'] * 100
                st.metric("Confidence", f"{confidence_percent:.1f}%")
                
                # Progress bar for confidence
                st.progress(result['confidence'])
                
                if confidence_percent > 70:
                    st.success("High confidence match!")
                elif confidence_percent > 40:
                    st.warning("Medium confidence match")
                else:
                    st.error("Low confidence match")
            else:
                st.info("No match found. Try drawing a clearer shape.")
        else:
            st.info("Upload an image and click 'Analyze' to see AI predictions")
        
        # Shape Gallery
        st.subheader("🖼️ Shape Gallery")
        if air_drawing_system.image_database:
            cols = st.columns(2)
            for i, shape in enumerate(air_drawing_system.image_database):
                with cols[i % 2]:
                    shape_img = Image.open(shape['path'])
                    st.image(shape_img, caption=shape['name'].title(), width=100)

def process_image(air_drawing_system, image_bgr):
    """Process an image for hand detection and shape matching"""
    try:
        # Convert BGR to RGB for MediaPipe
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
        results = air_drawing_system.hands.process(image_rgb)
        
        # Update stats
        st.session_state.frames_processed += 1
        
        # Create output image
        output_image = image_rgb.copy()
        
        if results.multi_hand_landmarks:
            # Draw hand landmarks
            for hand_landmarks in results.multi_hand_landmarks:
                air_drawing_system.mp_drawing.draw_landmarks(
                    output_image, 
                    hand_landmarks, 
                    air_drawing_system.mp_hands.HAND_CONNECTIONS
                )
                
                # Process hand for drawing detection
                is_drawing, finger_pos = air_drawing_system.process_hand_landmarks(
                    image_rgb, hand_landmarks.landmark
                )
                
                # Add drawing indicator
                if is_drawing:
                    cv2.circle(output_image, finger_pos, 10, (255, 0, 0), -1)
                    cv2.putText(output_image, "Drawing", (finger_pos[0] + 20, finger_pos[1]), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            # Display processed image
            st.image(output_image, caption="Hand Detection Result", use_column_width=True)
            
            # Check if we have a drawing to match
            if not air_drawing_system.is_drawing and len(air_drawing_system.drawing_points) > 50:
                drawn_image = air_drawing_system.create_drawing_image()
                if drawn_image is not None:
                    # Find best match
                    match_result = air_drawing_system.find_best_match(drawn_image)
                    st.session_state.match_result = match_result
                    
                    if match_result:
                        st.session_state.matches_found += 1
                        st.success(f"Found match: {match_result['match']['name'].title()}")
                    else:
                        st.warning("No good match found")
                    
                    # Display drawing
                    st.image(drawn_image, caption="Extracted Drawing", width=300)
                    
                    # Clear drawing points
                    air_drawing_system.drawing_points = []
            
        else:
            st.image(output_image, caption="No hands detected", use_column_width=True)
            st.warning("No hands detected in the image")
            
    except Exception as e:
        st.error(f"Error processing image: {e}")

if __name__ == "__main__":
    main()
