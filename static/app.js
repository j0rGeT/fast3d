/**
 * Fast3D Web Application Frontend
 * 
 * Handles UI interactions, file uploads, real-time communication,
 * and 3D model visualization using Three.js
 */

class Fast3DApp {
    constructor() {
        this.socket = null;
        this.currentTask = null;
        this.viewers = {};
        
        this.init();
    }

    init() {
        console.log('🚀 Initializing Fast3D App');
        
        // Initialize Socket.IO connection
        this.initSocket();
        
        // Setup event listeners
        this.setupEventListeners();
        
        // Initialize Three.js viewers
        this.initViewers();
        
        // Load gallery on startup
        this.loadGallery();
        
        console.log('✅ Fast3D App initialized');
    }

    initSocket() {
        // Connect to Socket.IO server
        this.socket = io();
        
        this.socket.on('connect', () => {
            console.log('🔌 Connected to server');
            this.showNotification('Connected to Fast3D server', 'success');
        });

        this.socket.on('disconnect', () => {
            console.log('🔌 Disconnected from server');
            this.showNotification('Disconnected from server', 'warning');
        });

        this.socket.on('task_update', (data) => {
            console.log('📊 Task update:', data);
            this.handleTaskUpdate(data);
        });

        this.socket.on('status', (data) => {
            console.log('📡 Status:', data.message);
        });
    }

    setupEventListeners() {
        // Text form submission
        document.getElementById('textForm').addEventListener('submit', (e) => {
            e.preventDefault();
            this.submitTextGeneration();
        });

        // Image form submission
        document.getElementById('imageForm').addEventListener('submit', (e) => {
            e.preventDefault();
            this.submitImageGeneration();
        });

        // Multimodal form submission
        document.getElementById('multimodalForm').addEventListener('submit', (e) => {
            e.preventDefault();
            this.submitMultimodalGeneration();
        });

        // File upload areas
        this.setupFileUpload('imageUploadArea', 'imageInput', this.handleImageUpload.bind(this));
        this.setupFileUpload('multimodalUploadArea', 'multimodalImageInput', this.handleMultimodalImageUpload.bind(this));

        // Gallery refresh
        document.getElementById('refreshGallery').addEventListener('click', () => {
            this.loadGallery();
        });

        // Tab change events
        document.querySelectorAll('[data-bs-toggle="tab"]').forEach(tab => {
            tab.addEventListener('shown.bs.tab', (e) => {
                const target = e.target.getAttribute('data-bs-target');
                if (target === '#gallery-panel') {
                    this.loadGallery();
                }
            });
        });
    }

    setupFileUpload(areaId, inputId, callback) {
        const uploadArea = document.getElementById(areaId);
        const fileInput = document.getElementById(inputId);

        // Click to browse
        uploadArea.addEventListener('click', () => {
            fileInput.click();
        });

        // File input change
        fileInput.addEventListener('change', callback);

        // Drag and drop
        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });

        uploadArea.addEventListener('dragleave', () => {
            uploadArea.classList.remove('dragover');
        });

        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                fileInput.files = files;
                callback({ target: { files } });
            }
        });
    }

    handleImageUpload(event) {
        const file = event.target.files[0];
        if (file) {
            this.displayImagePreview(file, 'imagePreview');
            document.getElementById('imageSubmitBtn').disabled = false;
        }
    }

    handleMultimodalImageUpload(event) {
        const file = event.target.files[0];
        if (file) {
            this.displayImagePreview(file, 'multimodalImagePreview');
            this.updateMultimodalSubmitButton();
        }
    }

    displayImagePreview(file, containerId) {
        const reader = new FileReader();
        reader.onload = (e) => {
            const container = document.getElementById(containerId);
            container.innerHTML = `
                <img src="${e.target.result}" class="preview-image" alt="Preview">
                <p class="mt-2 text-muted">${file.name} (${this.formatFileSize(file.size)})</p>
            `;
        };
        reader.readAsDataURL(file);
    }

    updateMultimodalSubmitButton() {
        const textInput = document.getElementById('multimodalTextInput').value.trim();
        const imageInput = document.getElementById('multimodalImageInput').files[0];
        const submitBtn = document.getElementById('multimodalSubmitBtn');
        
        submitBtn.disabled = !(textInput && imageInput);
    }

    // Check multimodal form on text input
    setupMultimodalValidation() {
        document.getElementById('multimodalTextInput').addEventListener('input', () => {
            this.updateMultimodalSubmitButton();
        });
    }

    async submitTextGeneration() {
        const text = document.getElementById('textInput').value.trim();
        const method = document.getElementById('textMethod').value;

        if (!text) {
            this.showNotification('Please enter a text description', 'error');
            return;
        }

        this.showProgress('text', 'Starting text-to-3D generation...');

        try {
            const response = await fetch('/api/generate/text', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ text, method })
            });

            const data = await response.json();

            if (response.ok) {
                this.currentTask = { id: data.task_id, type: 'text' };
                this.socket.emit('join_task', { task_id: data.task_id });
                this.showNotification('Generation started!', 'success');
            } else {
                throw new Error(data.error || 'Generation failed');
            }
        } catch (error) {
            this.hideProgress('text');
            this.showNotification(error.message, 'error');
        }
    }

    async submitImageGeneration() {
        const fileInput = document.getElementById('imageInput');
        const method = document.getElementById('imageMethod').value;

        if (!fileInput.files[0]) {
            this.showNotification('Please select an image file', 'error');
            return;
        }

        this.showProgress('image', 'Starting image-to-3D generation...');

        const formData = new FormData();
        formData.append('image', fileInput.files[0]);
        formData.append('method', method);

        try {
            const response = await fetch('/api/generate/image', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (response.ok) {
                this.currentTask = { id: data.task_id, type: 'image' };
                this.socket.emit('join_task', { task_id: data.task_id });
                this.showNotification('Generation started!', 'success');
            } else {
                throw new Error(data.error || 'Generation failed');
            }
        } catch (error) {
            this.hideProgress('image');
            this.showNotification(error.message, 'error');
        }
    }

    async submitMultimodalGeneration() {
        const text = document.getElementById('multimodalTextInput').value.trim();
        const fileInput = document.getElementById('multimodalImageInput');

        if (!text || !fileInput.files[0]) {
            this.showNotification('Please provide both text and image', 'error');
            return;
        }

        this.showProgress('multimodal', 'Starting multimodal generation...');

        const formData = new FormData();
        formData.append('text', text);
        formData.append('image', fileInput.files[0]);

        try {
            const response = await fetch('/api/generate/multimodal', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (response.ok) {
                this.currentTask = { id: data.task_id, type: 'multimodal' };
                this.socket.emit('join_task', { task_id: data.task_id });
                this.showNotification('Generation started!', 'success');
            } else {
                throw new Error(data.error || 'Generation failed');
            }
        } catch (error) {
            this.hideProgress('multimodal');
            this.showNotification(error.message, 'error');
        }
    }

    handleTaskUpdate(data) {
        if (!this.currentTask || data.task_id !== this.currentTask.id) {
            return;
        }

        const type = this.currentTask.type;

        // Update progress
        this.updateProgress(type, data.progress, data.message);

        if (data.status === 'completed') {
            this.hideProgress(type);
            this.showResult(type, data);
            this.showNotification('3D model generated successfully!', 'success');
            this.loadGallery(); // Refresh gallery
        } else if (data.status === 'error') {
            this.hideProgress(type);
            this.showNotification(data.message, 'error');
        }
    }

    showProgress(type, message) {
        const progressContainer = document.getElementById(`${type}Progress`);
        const progressText = document.getElementById(`${type}ProgressText`);
        const progressBar = document.getElementById(`${type}ProgressBar`);
        const progressPercent = document.getElementById(`${type}ProgressPercent`);

        progressContainer.style.display = 'block';
        progressText.textContent = message;
        progressBar.style.width = '0%';
        progressPercent.textContent = '0%';
    }

    updateProgress(type, progress, message) {
        const progressText = document.getElementById(`${type}ProgressText`);
        const progressBar = document.getElementById(`${type}ProgressBar`);
        const progressPercent = document.getElementById(`${type}ProgressPercent`);

        progressText.textContent = message;
        progressBar.style.width = `${progress}%`;
        progressPercent.textContent = `${progress}%`;
    }

    hideProgress(type) {
        const progressContainer = document.getElementById(`${type}Progress`);
        progressContainer.style.display = 'none';
    }

    showResult(type, data) {
        const resultContainer = document.getElementById(`${type}Result`);
        const modelInfo = document.getElementById(`${type}ModelInfo`);

        // Show result container
        resultContainer.style.display = 'block';

        // Display 3D model
        this.load3DModel(type, data.output_url);

        // Display model information
        modelInfo.innerHTML = `
            <h5><i class="fas fa-info-circle me-2"></i>Model Information</h5>
            <div class="row">
                <div class="col-md-6">
                    <p><strong>Vertices:</strong> ${data.metadata.vertices}</p>
                    <p><strong>Faces:</strong> ${data.metadata.faces}</p>
                    ${data.metadata.generator ? `<p><strong>Generator:</strong> ${data.metadata.generator}</p>` : ''}
                </div>
                <div class="col-md-6">
                    <p><strong>Generated:</strong> ${new Date(data.end_time).toLocaleString()}</p>
                    ${data.input_text ? `<p><strong>Input:</strong> ${data.input_text}</p>` : ''}
                </div>
            </div>
            <div class="mt-3">
                <a href="${data.download_url}" class="btn btn-success me-2">
                    <i class="fas fa-download me-2"></i>Download OBJ
                </a>
                <button class="btn btn-info" onclick="app.resetViewer('${type}')">
                    <i class="fas fa-sync-alt me-2"></i>Reset View
                </button>
            </div>
        `;
    }

    initViewers() {
        const viewerIds = ['textModelViewer', 'imageModelViewer', 'multimodalModelViewer'];
        
        viewerIds.forEach(id => {
            this.viewers[id] = null;
        });
    }

    load3DModel(type, modelUrl) {
        const containerId = `${type}ModelViewer`;
        const container = document.getElementById(containerId);

        // Clear previous viewer
        container.innerHTML = '';

        // Create Three.js scene
        const scene = new THREE.Scene();
        scene.background = new THREE.Color(0xf0f0f0);

        // Camera
        const camera = new THREE.PerspectiveCamera(75, container.clientWidth / container.clientHeight, 0.1, 1000);
        camera.position.set(0, 0, 5);

        // Renderer
        const renderer = new THREE.WebGLRenderer({ antialias: true });
        renderer.setSize(container.clientWidth, container.clientHeight);
        renderer.shadowMap.enabled = true;
        renderer.shadowMap.type = THREE.PCFSoftShadowMap;
        container.appendChild(renderer.domElement);

        // Lights
        const ambientLight = new THREE.AmbientLight(0x404040, 0.6);
        scene.add(ambientLight);

        const directionalLight = new THREE.DirectionalLight(0xffffff, 0.8);
        directionalLight.position.set(1, 1, 1);
        directionalLight.castShadow = true;
        scene.add(directionalLight);

        // Controls
        const controls = new THREE.OrbitControls(camera, renderer.domElement);
        controls.enableDamping = true;
        controls.dampingFactor = 0.05;

        // Load model
        const loader = new THREE.OBJLoader();
        loader.load(
            modelUrl,
            (object) => {
                // Center and scale the object
                const box = new THREE.Box3().setFromObject(object);
                const center = box.getCenter(new THREE.Vector3());
                const size = box.getSize(new THREE.Vector3());
                
                object.position.sub(center);
                
                const maxDim = Math.max(size.x, size.y, size.z);
                const scale = 2 / maxDim;
                object.scale.setScalar(scale);

                // Apply materials
                object.traverse((child) => {
                    if (child instanceof THREE.Mesh) {
                        child.material = new THREE.MeshPhongMaterial({
                            color: 0x888888,
                            shininess: 100
                        });
                        child.castShadow = true;
                        child.receiveShadow = true;
                    }
                });

                scene.add(object);
            },
            (progress) => {
                console.log('Loading progress:', progress);
            },
            (error) => {
                console.error('Error loading model:', error);
                container.innerHTML = `
                    <div class="d-flex align-items-center justify-content-center h-100">
                        <div class="text-center">
                            <i class="fas fa-exclamation-triangle fa-3x text-warning mb-3"></i>
                            <h5>Failed to load 3D model</h5>
                            <p class="text-muted">Please try downloading the file directly</p>
                        </div>
                    </div>
                `;
            }
        );

        // Animation loop
        const animate = () => {
            requestAnimationFrame(animate);
            controls.update();
            renderer.render(scene, camera);
        };
        animate();

        // Handle window resize
        const handleResize = () => {
            camera.aspect = container.clientWidth / container.clientHeight;
            camera.updateProjectionMatrix();
            renderer.setSize(container.clientWidth, container.clientHeight);
        };
        window.addEventListener('resize', handleResize);

        // Store viewer reference
        this.viewers[containerId] = {
            scene, camera, renderer, controls, handleResize
        };
    }

    resetViewer(type) {
        const containerId = `${type}ModelViewer`;
        const viewer = this.viewers[containerId];
        
        if (viewer) {
            viewer.camera.position.set(0, 0, 5);
            viewer.controls.reset();
        }
    }

    async loadGallery() {
        const galleryContainer = document.getElementById('galleryContainer');
        
        try {
            const response = await fetch('/api/models');
            const data = await response.json();

            if (data.models.length === 0) {
                galleryContainer.innerHTML = `
                    <div class="col-12">
                        <div class="text-center py-5">
                            <i class="fas fa-images fa-3x text-muted mb-3"></i>
                            <h5>No models generated yet</h5>
                            <p class="text-muted">Generate your first 3D model to see it here!</p>
                        </div>
                    </div>
                `;
                return;
            }

            galleryContainer.innerHTML = '';
            
            data.models.forEach(model => {
                const modelCard = document.createElement('div');
                modelCard.className = 'col-md-4';
                modelCard.innerHTML = `
                    <div class="model-card">
                        <div class="d-flex justify-content-between align-items-start mb-2">
                            <h6 class="mb-0">${model.filename}</h6>
                            <small class="text-muted">${this.formatFileSize(model.size)}</small>
                        </div>
                        <p class="text-muted small mb-2">
                            Created: ${new Date(model.created).toLocaleString()}
                        </p>
                        <div class="d-flex gap-2">
                            <a href="${model.url}" class="btn btn-sm btn-outline-primary flex-fill" target="_blank">
                                <i class="fas fa-eye me-1"></i>View
                            </a>
                            <a href="${model.url}" class="btn btn-sm btn-outline-success flex-fill" download>
                                <i class="fas fa-download me-1"></i>Download
                            </a>
                        </div>
                    </div>
                `;
                galleryContainer.appendChild(modelCard);
            });

        } catch (error) {
            console.error('Failed to load gallery:', error);
            galleryContainer.innerHTML = `
                <div class="col-12">
                    <div class="alert alert-warning">
                        <i class="fas fa-exclamation-triangle me-2"></i>
                        Failed to load gallery. Please try refreshing.
                    </div>
                </div>
            `;
        }
    }

    showNotification(message, type = 'info') {
        // Create notification element
        const notification = document.createElement('div');
        notification.className = `alert alert-${type === 'error' ? 'danger' : type} alert-dismissible fade show position-fixed`;
        notification.style.cssText = 'top: 20px; right: 20px; z-index: 9999; min-width: 300px;';
        
        const icon = {
            success: 'fas fa-check-circle',
            error: 'fas fa-exclamation-circle',
            warning: 'fas fa-exclamation-triangle',
            info: 'fas fa-info-circle'
        }[type] || 'fas fa-info-circle';

        notification.innerHTML = `
            <i class="${icon} me-2"></i>${message}
            <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
        `;

        document.body.appendChild(notification);

        // Auto remove after 5 seconds
        setTimeout(() => {
            if (notification.parentNode) {
                notification.remove();
            }
        }, 5000);
    }

    formatFileSize(bytes) {
        if (bytes === 0) return '0 Bytes';
        const k = 1024;
        const sizes = ['Bytes', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
    }
}

// Initialize app when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    window.app = new Fast3DApp();
    
    // Setup multimodal validation
    document.getElementById('multimodalTextInput').addEventListener('input', () => {
        window.app.updateMultimodalSubmitButton();
    });
});