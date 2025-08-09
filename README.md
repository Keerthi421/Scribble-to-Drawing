# 🎨 Air Drawing to Reality

An advanced real-time system that lets you draw shapes in the air with your finger using a webcam. The system recognizes air-drawn sketches, finds the most similar real-world image from a gallery, and displays the match with confidence scores.

## ✨ Features

- **Real-time Hand Tracking**: Uses MediaPipe for accurate hand detection and gesture recognition
- **Air Drawing Detection**: Recognizes when you're drawing with your index finger
- **Shape Recognition**: Uses Hu Moments for robust shape feature extraction
- **AI Matching**: Finds the best matching shape from a predefined gallery
- **Interactive Web Interface**: Beautiful Streamlit interface with real-time feedback
- **Performance Metrics**: Track processing speed and match accuracy

## 🚀 Technologies Used

- **Python**: Core programming language
- **Streamlit**: Modern web interface framework
- **MediaPipe**: Google's hand tracking solution
- **OpenCV**: Computer vision and image processing
- **NumPy**: Numerical computing for shape analysis
- **Hu Moments**: Mathematical shape descriptors for matching

## 📦 Installation

### Prerequisites

- Python 3.8 or higher
- Webcam (for real-time drawing)

### Setup

1. **Clone or download the project**:
   ```bash
   cd your-project-directory
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   streamlit run streamlit_app.py
   ```

4. **Open your browser**: Streamlit will automatically open `http://localhost:8501`

## 🎯 How to Use

### Method 1: Upload Image
1. Go to the "Upload Image" tab
2. Upload an image containing hand gestures
3. Click "Analyze Image" to process

### Method 2: Camera Input
1. Go to the "Camera" tab
2. Take a photo using your webcam
3. Click "Analyze Camera Image" to process

### Drawing Gestures
- **Index finger up, others down**: Drawing mode
- **Make a fist**: Stop drawing
- **Clear gesture**: The system will automatically match your completed drawing

## 🎨 Shape Gallery

The system comes with a pre-trained gallery of common shapes:
- Circle
- Triangle  
- Square
- Heart
- Star

## 📊 Technical Details

### Shape Recognition Pipeline

1. **Hand Detection**: MediaPipe detects hand landmarks in real-time
2. **Gesture Recognition**: Analyzes finger positions to determine drawing state
3. **Path Extraction**: Captures the drawing path when index finger is extended
4. **Feature Extraction**: Calculates Hu Moments for scale and rotation invariance
5. **Similarity Matching**: Compares with stored shape features using Euclidean distance
6. **Confidence Scoring**: Converts distance to confidence percentage

### Hu Moments Features

Hu Moments provide several advantages for shape matching:
- **Scale Invariant**: Works regardless of shape size
- **Rotation Invariant**: Matches shapes at any orientation
- **Translation Invariant**: Position independent matching
- **Robust**: Handles noise and imperfect drawings

## 🚀 Deployment Options

### Local Development
```bash
streamlit run streamlit_app.py
```

### Streamlit Cloud Deployment

1. **Push to GitHub**:
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git remote add origin your-github-repo-url
   git push -u origin main
   ```

2. **Deploy on Streamlit Cloud**:
   - Go to [share.streamlit.io](https://share.streamlit.io)
   - Connect your GitHub repository
   - Select `streamlit_app.py` as the main file
   - Click "Deploy"

### Heroku Deployment

1. **Create additional files**:

   `Procfile`:
   ```
   web: sh setup.sh && streamlit run streamlit_app.py
   ```

   `setup.sh`:
   ```bash
   mkdir -p ~/.streamlit/
   echo "\
   [general]\n\
   email = \"your-email@domain.com\"\n\
   " > ~/.streamlit/credentials.toml
   echo "\
   [server]\n\
   headless = true\n\
   enableCORS=false\n\
   port = $PORT\n\
   " > ~/.streamlit/config.toml
   ```

2. **Deploy to Heroku**:
   ```bash
   heroku create your-app-name
   git push heroku main
   ```

## 🎮 Performance Tips

### For Better Recognition:
- Use good lighting
- Draw shapes clearly and slowly
- Make sure your hand is fully visible
- Draw shapes that are reasonably sized
- Keep background simple and uncluttered

### System Requirements:
- Minimum 4GB RAM
- Webcam with 720p resolution
- Modern web browser (Chrome, Firefox, Safari)

## 🔧 Customization

### Adding New Shapes

1. **Create shape image generation function**:
   ```python
   def generate_custom_shape(self):
       img = np.zeros((200, 200, 3), dtype=np.uint8)
       # Your shape drawing code here
       return img
   ```

2. **Add to shape database**:
   ```python
   shapes['custom_shape'] = self.generate_custom_shape()
   ```

### Adjusting Sensitivity

Modify these parameters in `streamlit_app.py`:
```python
# Hand detection confidence
min_detection_confidence=0.7  # Lower = more sensitive
min_tracking_confidence=0.5   # Lower = more sensitive

# Drawing gesture threshold
# Adjust finger position comparisons for gesture detection
```

## 📈 Performance Metrics

The application tracks:
- **Frames Processed**: Total number of images analyzed
- **Matches Found**: Number of successful shape matches
- **Processing Time**: Real-time performance indicators
- **Confidence Scores**: Match quality (0-100%)

## 🐛 Troubleshooting

### Common Issues:

1. **Camera not working**:
   - Check camera permissions in browser
   - Try using image upload instead

2. **Poor recognition**:
   - Improve lighting conditions
   - Draw shapes more clearly
   - Check hand is fully in frame

3. **Slow performance**:
   - Close other applications
   - Use smaller image sizes
   - Check system requirements

### Dependencies Issues:

If you encounter numpy errors:
```bash
pip uninstall numpy
pip install numpy==1.26.4
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **MediaPipe** team for excellent hand tracking
- **OpenCV** community for computer vision tools
- **Streamlit** for the amazing web framework
- **NumPy** for numerical computing capabilities

## 📞 Support

If you encounter any issues or have questions:
1. Check the troubleshooting section
2. Create an issue on GitHub
3. Review the documentation

---

**Made with ❤️ using Python, Streamlit, and MediaPipe**
