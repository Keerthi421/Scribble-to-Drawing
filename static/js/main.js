// Air Drawing to Reality - Main JavaScript Application

class AirDrawingApp {
    constructor() {
        // DOM elements
        this.video = document.getElementById('webcam');
        this.canvas = document.getElementById('overlay-canvas');
        this.ctx = this.canvas.getContext('2d');
        this.startButton = document.getElementById('start-camera');
        this.resetButton = document.getElementById('reset-drawing');
        
        // Status elements
        this.statusDot = document.getElementById('connection-dot');
        this.statusText = document.getElementById('status-text');
        this.drawingIndicator = document.getElementById('drawing-indicator');
        
        // Result elements
        this.matchResult = document.getElementById('match-result');
        this.noMatch = document.getElementById('no-match');
        this.matchedImage = document.getElementById('matched-image');
        this.matchedName = document.getElementById('matched-name');
        this.confidenceBar = document.getElementById('confidence-bar');
        this.confidenceText = document.getElementById('confidence-text');
        
        // Performance elements
        this.processingTime = document.getElementById('processing-time');
        this.framesProcessed = document.getElementById('frames-processed');
        this.matchesFound = document.getElementById('matches-found');
        
        // Gallery
        this.galleryGrid = document.getElementById('gallery-grid');
        
        // Loading overlay
        this.loadingOverlay = document.getElementById('loading-overlay');
        
        // Application state
        this.isInitialized = false;
        this.isProcessing = false;
        this.stream = null;
        this.animationFrame = null;
        this.drawingTrail = [];
        this.fingerPosition = null;
        this.isDrawing = false;
        
        // Performance tracking
        this.stats = {
            framesProcessed: 0,
            matchesFound: 0,
            lastProcessTime: 0
        };
        
        // Frame rate control
        this.lastFrameTime = 0;
        this.frameInterval = 100; // Process every 100ms
        
        this.init();
    }
    
    async init() {
        console.log('Initializing Air Drawing App...');
        
        try {
            // Set up event listeners
            this.setupEventListeners();
            
            // Load gallery
            await this.loadGallery();
            
            // Hide loading overlay
            this.hideLoading();
            
            this.updateStatus('Ready to start', 'ready');
            this.isInitialized = true;
            
        } catch (error) {
            console.error('Initialization error:', error);
            this.updateStatus('Initialization failed', 'error');
            this.hideLoading();
        }
    }
    
    setupEventListeners() {
        this.startButton.addEventListener('click', () => this.startCamera());
        this.resetButton.addEventListener('click', () => this.resetDrawing());
        
        // Keyboard shortcuts
        document.addEventListener('keydown', (e) => {
            switch(e.key) {
                case ' ':
                    e.preventDefault();
                    if (!this.stream) {
                        this.startCamera();
                    } else {
                        this.resetDrawing();
                    }
                    break;
                case 'Escape':
                    this.resetDrawing();
                    break;
            }
        });
    }
    
    async loadGallery() {
        try {
            const response = await fetch('/gallery');
            const gallery = await response.json();
            
            this.galleryGrid.innerHTML = '';
            
            gallery.forEach(item => {
                const galleryItem = document.createElement('div');
                galleryItem.className = 'gallery-item bg-gray-100 rounded-lg p-2 text-center';
                galleryItem.innerHTML = `
                    <img src="${item.path}" alt="${item.name}" class="w-full h-16 object-contain rounded mb-2">
                    <span class="text-xs font-medium text-gray-700 capitalize">${item.name}</span>
                `;
                
                galleryItem.addEventListener('click', () => {
                    // Remove previous selection
                    document.querySelectorAll('.gallery-item').forEach(el => el.classList.remove('selected'));
                    // Add selection to clicked item
                    galleryItem.classList.add('selected');
                });
                
                this.galleryGrid.appendChild(galleryItem);
            });
            
        } catch (error) {
            console.error('Error loading gallery:', error);
            this.galleryGrid.innerHTML = '<p class="text-gray-500 text-sm col-span-2">Failed to load gallery</p>';
        }
    }
    
    async startCamera() {
        if (this.stream) return;
        
        try {
            this.updateStatus('Starting camera...', 'processing');
            
            this.stream = await navigator.mediaDevices.getUserMedia({
                video: {
                    width: { ideal: 640 },
                    height: { ideal: 480 },
                    facingMode: 'user'
                }
            });
            
            this.video.srcObject = this.stream;
            
            this.video.addEventListener('loadedmetadata', () => {
                this.setupCanvas();
                this.startProcessing();
                this.updateStatus('Camera active - Draw with your finger!', 'connected');
                
                this.startButton.textContent = 'Camera Active';
                this.startButton.disabled = true;
                this.resetButton.disabled = false;
            });
            
        } catch (error) {
            console.error('Camera access error:', error);
            this.updateStatus('Camera access denied', 'error');
            
            // Show helpful error message
            alert('Camera access is required for air drawing. Please allow camera permissions and try again.');
        }
    }
    
    setupCanvas() {
        this.canvas.width = this.video.videoWidth;
        this.canvas.height = this.video.videoHeight;
        this.canvas.style.width = '100%';
        this.canvas.style.height = 'auto';
    }
    
    startProcessing() {
        const processFrame = (timestamp) => {
            if (!this.stream) return;
            
            // Control frame rate
            if (timestamp - this.lastFrameTime >= this.frameInterval) {
                this.processVideoFrame();
                this.lastFrameTime = timestamp;
            }
            
            this.animationFrame = requestAnimationFrame(processFrame);
        };
        
        processFrame(0);
    }
    
    async processVideoFrame() {
        if (this.isProcessing || !this.video.videoWidth) return;
        
        this.isProcessing = true;
        const startTime = performance.now();
        
        try {
            // Capture current frame
            const canvas = document.createElement('canvas');
            canvas.width = this.video.videoWidth;
            canvas.height = this.video.videoHeight;
            const ctx = canvas.getContext('2d');
            ctx.drawImage(this.video, 0, 0);
            
            // Convert to base64
            const imageData = canvas.toDataURL('image/jpeg', 0.8);
            
            // Send to backend
            const response = await fetch('/process_frame', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ image: imageData })
            });
            
            if (!response.ok) {
                throw new Error(`HTTP ${response.status}`);
            }
            
            const result = await response.json();
            this.handleProcessingResult(result);
            
            // Update performance stats
            const processingTime = performance.now() - startTime;
            this.stats.framesProcessed++;
            this.stats.lastProcessTime = processingTime;
            this.updatePerformanceStats();
            
        } catch (error) {
            console.error('Frame processing error:', error);
            this.updateStatus('Processing error', 'error');
        } finally {
            this.isProcessing = false;
        }
    }
    
    handleProcessingResult(result) {
        // Update drawing state
        if (result.drawing !== this.isDrawing) {
            this.isDrawing = result.drawing;
            this.updateDrawingIndicator();
        }
        
        // Update finger position and drawing trail
        if (result.finger_position) {
            this.updateFingerPosition(result.finger_position);
            
            if (this.isDrawing) {
                this.addToDrawingTrail(result.finger_position);
            }
        }
        
        // Handle shape match
        if (result.drawing_complete && result.match) {
            this.displayMatch(result.match);
            this.stats.matchesFound++;
        }
        
        // Clear canvas and redraw
        this.redrawCanvas();
    }
    
    updateDrawingIndicator() {
        if (this.isDrawing) {
            this.drawingIndicator.style.opacity = '1';
            this.drawingIndicator.textContent = 'Drawing...';
            this.drawingIndicator.className = 'absolute top-4 left-4 bg-red-500 text-white px-3 py-1 rounded-full text-sm font-medium opacity-1 transition-opacity duration-300';
        } else if (this.drawingTrail.length > 0) {
            this.drawingIndicator.textContent = 'Processing...';
            this.drawingIndicator.className = 'absolute top-4 left-4 bg-blue-500 text-white px-3 py-1 rounded-full text-sm font-medium opacity-1 transition-opacity duration-300';
        } else {
            this.drawingIndicator.style.opacity = '0';
        }
    }
    
    updateFingerPosition(position) {
        this.fingerPosition = {
            x: (position[0] / this.video.videoWidth) * this.canvas.width,
            y: (position[1] / this.video.videoHeight) * this.canvas.height
        };
    }
    
    addToDrawingTrail(position) {
        const canvasPos = {
            x: (position[0] / this.video.videoWidth) * this.canvas.width,
            y: (position[1] / this.video.videoHeight) * this.canvas.height,
            timestamp: Date.now()
        };
        
        this.drawingTrail.push(canvasPos);
        
        // Limit trail length for performance
        if (this.drawingTrail.length > 200) {
            this.drawingTrail.shift();
        }
    }
    
    redrawCanvas() {
        this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
        
        // Draw trail
        if (this.drawingTrail.length > 1) {
            this.ctx.strokeStyle = '#ff6b6b';
            this.ctx.lineWidth = 4;
            this.ctx.lineCap = 'round';
            this.ctx.lineJoin = 'round';
            this.ctx.globalAlpha = 0.8;
            
            this.ctx.beginPath();
            this.ctx.moveTo(this.drawingTrail[0].x, this.drawingTrail[0].y);
            
            for (let i = 1; i < this.drawingTrail.length; i++) {
                // Fade older points
                const age = Date.now() - this.drawingTrail[i].timestamp;
                const alpha = Math.max(0.1, 1 - (age / 2000));
                this.ctx.globalAlpha = alpha * 0.8;
                
                this.ctx.lineTo(this.drawingTrail[i].x, this.drawingTrail[i].y);
            }
            
            this.ctx.stroke();
            this.ctx.globalAlpha = 1;
        }
        
        // Draw finger position
        if (this.fingerPosition) {
            this.ctx.fillStyle = this.isDrawing ? '#ff6b6b' : '#4ecdc4';
            this.ctx.beginPath();
            this.ctx.arc(this.fingerPosition.x, this.fingerPosition.y, 6, 0, 2 * Math.PI);
            this.ctx.fill();
            
            // Add white border
            this.ctx.strokeStyle = 'white';
            this.ctx.lineWidth = 2;
            this.ctx.stroke();
        }
    }
    
    displayMatch(match) {
        // Hide no-match message
        this.noMatch.classList.add('hidden');
        
        // Update match result
        this.matchedImage.src = match.path;
        this.matchedName.textContent = match.name.charAt(0).toUpperCase() + match.name.slice(1);
        
        // Animate confidence bar
        const confidencePercent = Math.round(match.confidence * 100);
        this.confidenceText.textContent = `${confidencePercent}%`;
        
        setTimeout(() => {
            this.confidenceBar.style.width = `${confidencePercent}%`;
        }, 100);
        
        // Show result with animation
        this.matchResult.classList.remove('hidden');
        this.matchResult.querySelector('.match-animation').style.animation = 'none';
        
        setTimeout(() => {
            this.matchResult.querySelector('.match-animation').style.animation = 'matchFound 0.8s ease-out';
        }, 10);
        
        // Auto-reset after a few seconds
        setTimeout(() => {
            this.resetDrawing();
        }, 4000);
    }
    
    async resetDrawing() {
        try {
            // Clear local drawing state
            this.drawingTrail = [];
            this.fingerPosition = null;
            this.isDrawing = false;
            
            // Clear canvas
            this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
            
            // Hide results
            this.matchResult.classList.add('hidden');
            this.noMatch.classList.remove('hidden');
            this.confidenceBar.style.width = '0%';
            this.updateDrawingIndicator();
            
            // Reset backend state
            await fetch('/reset_drawing', { method: 'POST' });
            
        } catch (error) {
            console.error('Reset error:', error);
        }
    }
    
    updateStatus(message, type) {
        this.statusText.textContent = message;
        
        // Reset classes
        this.statusDot.className = 'w-3 h-3 rounded-full';
        
        switch (type) {
            case 'connected':
                this.statusDot.classList.add('status-connected');
                break;
            case 'processing':
                this.statusDot.classList.add('status-processing');
                break;
            case 'error':
                this.statusDot.classList.add('status-error');
                break;
            default:
                this.statusDot.classList.add('bg-gray-400');
        }
    }
    
    updatePerformanceStats() {
        this.processingTime.textContent = `${Math.round(this.stats.lastProcessTime)}ms`;
        this.framesProcessed.textContent = this.stats.framesProcessed.toString();
        this.matchesFound.textContent = this.stats.matchesFound.toString();
    }
    
    hideLoading() {
        this.loadingOverlay.style.opacity = '0';
        setTimeout(() => {
            this.loadingOverlay.style.display = 'none';
        }, 300);
    }
    
    // Cleanup method
    destroy() {
        if (this.stream) {
            this.stream.getTracks().forEach(track => track.stop());
        }
        
        if (this.animationFrame) {
            cancelAnimationFrame(this.animationFrame);
        }
    }
}

// Initialize the application when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    window.airDrawingApp = new AirDrawingApp();
});

// Cleanup on page unload
window.addEventListener('beforeunload', () => {
    if (window.airDrawingApp) {
        window.airDrawingApp.destroy();
    }
});

