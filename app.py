"""
Fast3D Web Application

Flask-based web server for multimodal 3D model generation.
Provides REST API endpoints and real-time communication for 3D model generation.
"""

import os
import uuid
import json
import time
import asyncio
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from pathlib import Path

import numpy as np
from flask import Flask, request, jsonify, send_file, send_from_directory, render_template
from flask_cors import CORS
from flask_socketio import SocketIO, emit
from werkzeug.utils import secure_filename
from PIL import Image
import trimesh

# Import our 3D generation modules
from multimodal_3d_generator import MultiModal3DGenerator, GenerationConfig
from neural_text_to_3d import NeuralTextTo3D, create_procedural_fallback
from image_to_3d import ImageTo3DConverter
from text_to_3d import TextTo3DGenerator


class Fast3DServer:
    """Main server class for Fast3D web application."""
    
    def __init__(self):
        self.app = Flask(__name__)
        self.app.config['SECRET_KEY'] = 'fast3d-secret-key-2024'
        self.app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
        
        # Enable CORS for all routes
        CORS(self.app, resources={r"/api/*": {"origins": "*"}})
        
        # Initialize SocketIO for real-time communication
        self.socketio = SocketIO(self.app, cors_allowed_origins="*", async_mode='threading')
        
        # Setup directories
        self.setup_directories()
        
        # Initialize 3D generators
        self.init_generators()
        
        # Setup routes
        self.setup_routes()
        self.setup_socketio_events()
        
        # Track active generation tasks
        self.active_tasks = {}
    
    def setup_directories(self):
        """Create necessary directories for the application."""
        self.base_dir = Path(__file__).parent
        self.upload_dir = self.base_dir / "uploads"
        self.output_dir = self.base_dir / "outputs"
        self.static_dir = self.base_dir / "static"
        self.templates_dir = self.base_dir / "templates"
        
        # Create directories
        for directory in [self.upload_dir, self.output_dir, self.static_dir, self.templates_dir]:
            directory.mkdir(exist_ok=True)
        
        # Allowed file extensions
        self.allowed_extensions = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}
    
    def init_generators(self):
        """Initialize 3D model generators."""
        print("🚀 Initializing 3D generators...")
        
        self.generators = {}
        
        try:
            config = GenerationConfig()
            config.mesh_quality = "medium"
            config.enable_postprocessing = True
            self.generators['multimodal'] = MultiModal3DGenerator(config)
            print("✅ Multimodal generator initialized")
        except Exception as e:
            print(f"⚠️ Multimodal generator failed: {e}")
        
        try:
            self.generators['neural'] = NeuralTextTo3D()
            print("✅ Neural text generator initialized")
        except Exception as e:
            print(f"⚠️ Neural generator failed: {e}")
        
        try:
            self.generators['image'] = ImageTo3DConverter()
            print("✅ Image-to-3D generator initialized")
        except Exception as e:
            print(f"⚠️ Image generator failed: {e}")
        
        try:
            self.generators['basic'] = TextTo3DGenerator()
            print("✅ Basic text generator initialized")
        except Exception as e:
            print(f"⚠️ Basic generator failed: {e}")
    
    def setup_routes(self):
        """Setup Flask routes."""
        
        @self.app.route('/')
        def index():
            """Serve the main application page."""
            return render_template('index.html')
        
        @self.app.route('/api/health')
        def health_check():
            """Health check endpoint."""
            return jsonify({
                'status': 'healthy',
                'timestamp': datetime.now().isoformat(),
                'generators': list(self.generators.keys())
            })
        
        @self.app.route('/api/generate/text', methods=['POST'])
        def generate_from_text():
            """Generate 3D model from text description."""
            try:
                data = request.get_json()
                text = data.get('text', '').strip()
                method = data.get('method', 'multimodal')
                
                if not text:
                    return jsonify({'error': 'Text description is required'}), 400
                
                # Generate unique task ID
                task_id = str(uuid.uuid4())
                
                # Start generation in background
                self.socketio.start_background_task(self._generate_text_task, task_id, text, method)
                
                return jsonify({
                    'task_id': task_id,
                    'status': 'started',
                    'message': 'Text-to-3D generation started'
                })
                
            except Exception as e:
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/api/generate/image', methods=['POST'])
        def generate_from_image():
            """Generate 3D model from uploaded image."""
            try:
                if 'image' not in request.files:
                    return jsonify({'error': 'No image file provided'}), 400
                
                file = request.files['image']
                if file.filename == '':
                    return jsonify({'error': 'No file selected'}), 400
                
                if not self._allowed_file(file.filename):
                    return jsonify({'error': 'Invalid file type'}), 400
                
                # Save uploaded file
                filename = secure_filename(file.filename)
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                filename = f"{timestamp}_{filename}"
                filepath = self.upload_dir / filename
                file.save(filepath)
                
                # Get generation method
                method = request.form.get('method', 'depth_estimation')
                
                # Generate unique task ID
                task_id = str(uuid.uuid4())
                
                # Start generation in background
                self.socketio.start_background_task(
                    self._generate_image_task, task_id, str(filepath), method
                )
                
                return jsonify({
                    'task_id': task_id,
                    'status': 'started',
                    'message': 'Image-to-3D generation started'
                })
                
            except Exception as e:
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/api/generate/multimodal', methods=['POST'])
        def generate_multimodal():
            """Generate 3D model from text and image."""
            try:
                if 'image' not in request.files:
                    return jsonify({'error': 'No image file provided'}), 400
                
                file = request.files['image']
                text = request.form.get('text', '').strip()
                
                if not text:
                    return jsonify({'error': 'Text description is required'}), 400
                
                if file.filename == '' or not self._allowed_file(file.filename):
                    return jsonify({'error': 'Invalid image file'}), 400
                
                # Save uploaded file
                filename = secure_filename(file.filename)
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                filename = f"{timestamp}_{filename}"
                filepath = self.upload_dir / filename
                file.save(filepath)
                
                # Generate unique task ID
                task_id = str(uuid.uuid4())
                
                # Start generation in background
                self.socketio.start_background_task(
                    self._generate_multimodal_task, task_id, text, str(filepath)
                )
                
                return jsonify({
                    'task_id': task_id,
                    'status': 'started',
                    'message': 'Multimodal 3D generation started'
                })
                
            except Exception as e:
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/api/task/<task_id>')
        def get_task_status(task_id):
            """Get status of a generation task."""
            if task_id in self.active_tasks:
                return jsonify(self.active_tasks[task_id])
            else:
                return jsonify({'error': 'Task not found'}), 404
        
        @self.app.route('/api/download/<task_id>')
        def download_model(task_id):
            """Download generated 3D model."""
            if task_id not in self.active_tasks:
                return jsonify({'error': 'Task not found'}), 404
            
            task = self.active_tasks[task_id]
            if task['status'] != 'completed':
                return jsonify({'error': 'Task not completed'}), 400
            
            file_path = task.get('output_path')
            if not file_path or not os.path.exists(file_path):
                return jsonify({'error': 'File not found'}), 404
            
            return send_file(file_path, as_attachment=True)
        
        @self.app.route('/outputs/<path:filename>')
        def serve_output_file(filename):
            """Serve generated model files."""
            return send_from_directory(str(self.output_dir), filename)
        
        @self.app.route('/api/models')
        def list_models():
            """List all generated models."""
            models = []
            for file_path in self.output_dir.glob('*.obj'):
                stat = file_path.stat()
                models.append({
                    'filename': file_path.name,
                    'size': stat.st_size,
                    'created': datetime.fromtimestamp(stat.st_ctime).isoformat(),
                    'url': f'/outputs/{file_path.name}'
                })
            
            return jsonify({'models': models})
    
    def setup_socketio_events(self):
        """Setup SocketIO events for real-time communication."""
        
        @self.socketio.on('connect')
        def handle_connect():
            print(f"Client connected: {request.sid}")
            emit('status', {'message': 'Connected to Fast3D server'})
        
        @self.socketio.on('disconnect')
        def handle_disconnect():
            print(f"Client disconnected: {request.sid}")
        
        @self.socketio.on('join_task')
        def handle_join_task(data):
            """Join a specific task room for updates."""
            task_id = data.get('task_id')
            if task_id:
                # Join the task-specific room
                from flask_socketio import join_room
                join_room(task_id)
                emit('joined', {'task_id': task_id})
    
    def _allowed_file(self, filename):
        """Check if file extension is allowed."""
        return '.' in filename and \
               filename.rsplit('.', 1)[1].lower() in self.allowed_extensions
    
    def _generate_text_task(self, task_id: str, text: str, method: str):
        """Background task for text-to-3D generation."""
        try:
            # Update task status
            self.active_tasks[task_id] = {
                'status': 'processing',
                'progress': 0,
                'message': 'Starting text-to-3D generation...',
                'input_text': text,
                'method': method,
                'start_time': datetime.now().isoformat()
            }
            
            # Emit progress update
            self.socketio.emit('task_update', self.active_tasks[task_id], room=task_id)
            
            # Generate output filename
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_filename = f"text_{timestamp}_{task_id[:8]}.obj"
            output_path = self.output_dir / output_filename
            
            # Progress update
            self.active_tasks[task_id].update({
                'progress': 25,
                'message': 'Processing text description...'
            })
            self.socketio.emit('task_update', self.active_tasks[task_id], room=task_id)
            
            # Generate 3D model
            mesh = None
            metadata = {}
            
            if method == 'multimodal' and 'multimodal' in self.generators:
                mesh, metadata = self.generators['multimodal'].generate_from_text(
                    text, str(output_path)
                )
            elif method == 'neural' and 'neural' in self.generators:
                mesh = self.generators['neural'].generate_from_text(text)
                mesh.export(str(output_path))
                metadata = {'vertices': len(mesh.vertices), 'faces': len(mesh.faces)}
            elif 'basic' in self.generators:
                mesh = self.generators['basic'].generate(text, str(output_path), format='obj')
                metadata = self.generators['basic'].get_model_info(mesh)
            else:
                # Fallback
                mesh = create_procedural_fallback(text)
                mesh.export(str(output_path))
                metadata = {'vertices': len(mesh.vertices), 'faces': len(mesh.faces)}
            
            # Progress update
            self.active_tasks[task_id].update({
                'progress': 75,
                'message': 'Generating 3D mesh...'
            })
            self.socketio.emit('task_update', self.active_tasks[task_id], room=task_id)
            
            # Complete task
            self.active_tasks[task_id].update({
                'status': 'completed',
                'progress': 100,
                'message': 'Generation completed successfully!',
                'output_path': str(output_path),
                'output_url': f'/outputs/{output_filename}',
                'download_url': f'/api/download/{task_id}',
                'metadata': metadata,
                'end_time': datetime.now().isoformat()
            })
            
            self.socketio.emit('task_update', self.active_tasks[task_id], room=task_id)
            
        except Exception as e:
            # Handle error
            self.active_tasks[task_id].update({
                'status': 'error',
                'progress': 0,
                'message': f'Generation failed: {str(e)}',
                'error': str(e),
                'end_time': datetime.now().isoformat()
            })
            
            self.socketio.emit('task_update', self.active_tasks[task_id], room=task_id)
    
    def _generate_image_task(self, task_id: str, image_path: str, method: str):
        """Background task for image-to-3D generation."""
        try:
            # Update task status
            self.active_tasks[task_id] = {
                'status': 'processing',
                'progress': 0,
                'message': 'Starting image-to-3D generation...',
                'input_image': image_path,
                'method': method,
                'start_time': datetime.now().isoformat()
            }
            
            self.socketio.emit('task_update', self.active_tasks[task_id], room=task_id)
            
            # Generate output filename
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_filename = f"image_{timestamp}_{task_id[:8]}.obj"
            output_path = self.output_dir / output_filename
            
            # Progress update
            self.active_tasks[task_id].update({
                'progress': 25,
                'message': 'Processing image...'
            })
            self.socketio.emit('task_update', self.active_tasks[task_id], room=task_id)
            
            # Generate 3D model
            if 'image' in self.generators:
                mesh = self.generators['image'].single_image_to_3d(image_path, method=method)
                mesh.export(str(output_path))
                metadata = {
                    'vertices': len(mesh.vertices),
                    'faces': len(mesh.faces),
                    'method': method
                }
            else:
                raise Exception("Image generator not available")
            
            # Progress update
            self.active_tasks[task_id].update({
                'progress': 75,
                'message': 'Generating 3D mesh...'
            })
            self.socketio.emit('task_update', self.active_tasks[task_id], room=task_id)
            
            # Complete task
            self.active_tasks[task_id].update({
                'status': 'completed',
                'progress': 100,
                'message': 'Generation completed successfully!',
                'output_path': str(output_path),
                'output_url': f'/outputs/{output_filename}',
                'download_url': f'/api/download/{task_id}',
                'metadata': metadata,
                'end_time': datetime.now().isoformat()
            })
            
            self.socketio.emit('task_update', self.active_tasks[task_id], room=task_id)
            
        except Exception as e:
            # Handle error
            self.active_tasks[task_id].update({
                'status': 'error',
                'progress': 0,
                'message': f'Generation failed: {str(e)}',
                'error': str(e),
                'end_time': datetime.now().isoformat()
            })
            
            self.socketio.emit('task_update', self.active_tasks[task_id], room=task_id)
    
    def _generate_multimodal_task(self, task_id: str, text: str, image_path: str):
        """Background task for multimodal generation."""
        try:
            # Update task status
            self.active_tasks[task_id] = {
                'status': 'processing',
                'progress': 0,
                'message': 'Starting multimodal generation...',
                'input_text': text,
                'input_image': image_path,
                'start_time': datetime.now().isoformat()
            }
            
            self.socketio.emit('task_update', self.active_tasks[task_id], room=task_id)
            
            # Generate output filename
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_filename = f"multimodal_{timestamp}_{task_id[:8]}.obj"
            output_path = self.output_dir / output_filename
            
            # Progress updates
            self.active_tasks[task_id].update({
                'progress': 25,
                'message': 'Processing text and image...'
            })
            self.socketio.emit('task_update', self.active_tasks[task_id], room=task_id)
            
            # Generate 3D model
            if 'multimodal' in self.generators:
                mesh, metadata = self.generators['multimodal'].generate_from_multimodal(
                    text, image_path, str(output_path)
                )
            else:
                # Fallback to text generation
                mesh = create_procedural_fallback(text)
                mesh.export(str(output_path))
                metadata = {'vertices': len(mesh.vertices), 'faces': len(mesh.faces)}
            
            # Progress update
            self.active_tasks[task_id].update({
                'progress': 75,
                'message': 'Generating 3D mesh...'
            })
            self.socketio.emit('task_update', self.active_tasks[task_id], room=task_id)
            
            # Complete task
            self.active_tasks[task_id].update({
                'status': 'completed',
                'progress': 100,
                'message': 'Generation completed successfully!',
                'output_path': str(output_path),
                'output_url': f'/outputs/{output_filename}',
                'download_url': f'/api/download/{task_id}',
                'metadata': metadata,
                'end_time': datetime.now().isoformat()
            })
            
            self.socketio.emit('task_update', self.active_tasks[task_id], room=task_id)
            
        except Exception as e:
            # Handle error
            self.active_tasks[task_id].update({
                'status': 'error',
                'progress': 0,
                'message': f'Generation failed: {str(e)}',
                'error': str(e),
                'end_time': datetime.now().isoformat()
            })
            
            self.socketio.emit('task_update', self.active_tasks[task_id], room=task_id)
    
    def run(self, host='0.0.0.0', port=5000, debug=False):
        """Run the Flask application."""
        print(f"🌐 Starting Fast3D server on {host}:{port}")
        self.socketio.run(self.app, host=host, port=port, debug=debug)


# Create global server instance
server = Fast3DServer()

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description="Fast3D Web Server")
    parser.add_argument('--host', default='0.0.0.0', help='Host to bind to')
    parser.add_argument('--port', type=int, default=5000, help='Port to bind to')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    
    args = parser.parse_args()
    
    server.run(host=args.host, port=args.port, debug=args.debug)