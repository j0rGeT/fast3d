"""
Multimodal 3D Model Generator

Unified interface for generating 3D models from text descriptions, images,
or combined multimodal inputs using advanced neural networks and algorithms.
"""

import torch
import torch.nn as nn
import numpy as np
import trimesh
from typing import Dict, List, Tuple, Optional, Union, Any
from PIL import Image
import os
import json
from pathlib import Path

# Import our modules
from neural_text_to_3d import NeuralTextTo3D, TextEncoder, create_procedural_fallback
from image_to_3d import ImageTo3DConverter
from text_to_3d import TextTo3DGenerator


class MultiModalFusionNetwork(nn.Module):
    """Neural network for fusing text and image features."""
    
    def __init__(self, text_dim: int = 128, image_dim: int = 128, output_dim: int = 128):
        super().__init__()
        
        # Feature alignment layers
        self.text_projector = nn.Sequential(
            nn.Linear(text_dim, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim)
        )
        
        self.image_projector = nn.Sequential(
            nn.Linear(image_dim, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim)
        )
        
        # Cross-attention mechanism
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=output_dim, 
            num_heads=8, 
            batch_first=True
        )
        
        # Fusion layers
        self.fusion_net = nn.Sequential(
            nn.Linear(output_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, output_dim)
        )
    
    def forward(self, text_features: torch.Tensor, image_features: torch.Tensor) -> torch.Tensor:
        """
        Fuse text and image features.
        
        Args:
            text_features: Text features (batch_size, text_dim)
            image_features: Image features (batch_size, image_dim)
        
        Returns:
            Fused features (batch_size, output_dim)
        """
        # Project to common space
        text_proj = self.text_projector(text_features)
        image_proj = self.image_projector(image_features)
        
        # Add sequence dimension for attention
        text_seq = text_proj.unsqueeze(1)  # (batch, 1, dim)
        image_seq = image_proj.unsqueeze(1)  # (batch, 1, dim)
        
        # Cross-attention: text attending to image
        text_attended, _ = self.cross_attention(text_seq, image_seq, image_seq)
        text_attended = text_attended.squeeze(1)
        
        # Cross-attention: image attending to text
        image_attended, _ = self.cross_attention(image_seq, text_seq, text_seq)
        image_attended = image_attended.squeeze(1)
        
        # Concatenate and fuse
        combined = torch.cat([text_attended, image_attended], dim=-1)
        fused_features = self.fusion_net(combined)
        
        return fused_features


class ImageFeatureExtractor(nn.Module):
    """Extract features from images for 3D generation."""
    
    def __init__(self):
        super().__init__()
        
        # CNN backbone for image feature extraction
        self.backbone = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, 7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
            
            # Block 2
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # Block 3
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # Global average pooling
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            
            # Feature projection
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 128)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from image."""
        return self.backbone(x)


class GenerationConfig:
    """Configuration class for 3D generation parameters."""
    
    def __init__(self):
        # Generation methods
        self.text_method = "neural"  # "neural", "procedural", "advanced"
        self.image_method = "depth_estimation"  # "depth_estimation", "shape_from_shading"
        self.fusion_method = "attention"  # "attention", "concatenate", "weighted"
        
        # Quality settings
        self.resolution = 64
        self.mesh_quality = "medium"  # "low", "medium", "high"
        self.enable_postprocessing = True
        
        # Output settings
        self.output_format = "obj"  # "obj", "stl", "ply", "glb"
        self.include_textures = True
        self.include_materials = True
        
        # Performance settings
        self.device = "auto"  # "auto", "cpu", "cuda"
        self.batch_size = 1
        self.enable_caching = True
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            'text_method': self.text_method,
            'image_method': self.image_method,
            'fusion_method': self.fusion_method,
            'resolution': self.resolution,
            'mesh_quality': self.mesh_quality,
            'enable_postprocessing': self.enable_postprocessing,
            'output_format': self.output_format,
            'include_textures': self.include_textures,
            'include_materials': self.include_materials,
            'device': self.device,
            'batch_size': self.batch_size,
            'enable_caching': self.enable_caching
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'GenerationConfig':
        """Create config from dictionary."""
        config = cls()
        for key, value in config_dict.items():
            if hasattr(config, key):
                setattr(config, key, value)
        return config


class MultiModal3DGenerator:
    """Unified multimodal 3D model generator."""
    
    def __init__(self, config: Optional[GenerationConfig] = None):
        self.config = config or GenerationConfig()
        
        # Auto-detect device
        if self.config.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = self.config.device
        
        print(f"Initializing MultiModal3DGenerator on {self.device}")
        
        # Initialize generators
        self._init_generators()
        
        # Initialize fusion network
        self.fusion_network = MultiModalFusionNetwork().to(self.device)
        self.image_feature_extractor = ImageFeatureExtractor().to(self.device)
        
        # Cache for processed features
        self._feature_cache = {} if self.config.enable_caching else None
    
    def _init_generators(self):
        """Initialize individual generators."""
        try:
            # Text-to-3D generators
            self.neural_text_generator = NeuralTextTo3D(self.device)
            print("✅ Neural text generator initialized")
        except Exception as e:
            print(f"⚠️ Neural text generator failed: {e}")
            self.neural_text_generator = None
        
        try:
            self.procedural_text_generator = TextTo3DGenerator()
            print("✅ Procedural text generator initialized")
        except Exception as e:
            print(f"⚠️ Procedural text generator failed: {e}")
            self.procedural_text_generator = None
        
        try:
            # Image-to-3D generator
            self.image_generator = ImageTo3DConverter(self.device)
            print("✅ Image-to-3D generator initialized")
        except Exception as e:
            print(f"⚠️ Image-to-3D generator failed: {e}")
            self.image_generator = None
    
    def generate_from_text(self, text: str, output_path: Optional[str] = None) -> Tuple[trimesh.Trimesh, Dict]:
        """
        Generate 3D model from text description.
        
        Args:
            text: Text description
            output_path: Path to save the model
        
        Returns:
            Tuple of (mesh, metadata)
        """
        print(f"Generating from text: '{text}'")
        
        metadata = {
            'input_type': 'text',
            'input_text': text,
            'method': self.config.text_method,
            'device': self.device
        }
        
        try:
            if self.config.text_method == "neural" and self.neural_text_generator:
                mesh = self.neural_text_generator.generate_from_text(text)
                metadata['generator'] = 'neural'
            elif self.config.text_method == "procedural" and self.procedural_text_generator:
                mesh = self.procedural_text_generator.generate(text, output_path, self.config.output_format)
                metadata['generator'] = 'procedural'
            else:
                # Fallback
                mesh = create_procedural_fallback(text)
                metadata['generator'] = 'fallback'
                
        except Exception as e:
            print(f"⚠️ Text generation failed: {e}, using fallback")
            mesh = create_procedural_fallback(text)
            metadata['generator'] = 'fallback'
            metadata['error'] = str(e)
        
        # Post-processing
        if self.config.enable_postprocessing:
            mesh = self._post_process_mesh(mesh)
        
        # Save if requested
        if output_path:
            self._save_mesh(mesh, output_path, metadata)
        
        metadata['vertices'] = len(mesh.vertices)
        metadata['faces'] = len(mesh.faces)
        
        return mesh, metadata
    
    def generate_from_image(self, image_path: str, output_path: Optional[str] = None) -> Tuple[trimesh.Trimesh, Dict]:
        """
        Generate 3D model from image.
        
        Args:
            image_path: Path to input image
            output_path: Path to save the model
        
        Returns:
            Tuple of (mesh, metadata)
        """
        print(f"Generating from image: {image_path}")
        
        metadata = {
            'input_type': 'image',
            'input_image': image_path,
            'method': self.config.image_method,
            'device': self.device
        }
        
        try:
            if self.image_generator:
                mesh = self.image_generator.single_image_to_3d(image_path, self.config.image_method)
                metadata['generator'] = 'neural_image'
            else:
                raise Exception("Image generator not available")
                
        except Exception as e:
            print(f"⚠️ Image generation failed: {e}, creating default mesh")
            mesh = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
            metadata['generator'] = 'fallback'
            metadata['error'] = str(e)
        
        # Post-processing
        if self.config.enable_postprocessing:
            mesh = self._post_process_mesh(mesh)
        
        # Save if requested
        if output_path:
            self._save_mesh(mesh, output_path, metadata)
        
        metadata['vertices'] = len(mesh.vertices)
        metadata['faces'] = len(mesh.faces)
        
        return mesh, metadata
    
    def generate_from_multimodal(self, text: str, image_path: str, 
                                output_path: Optional[str] = None) -> Tuple[trimesh.Trimesh, Dict]:
        """
        Generate 3D model from both text and image.
        
        Args:
            text: Text description
            image_path: Path to input image
            output_path: Path to save the model
        
        Returns:
            Tuple of (mesh, metadata)
        """
        print(f"Generating from text + image: '{text}' + {image_path}")
        
        metadata = {
            'input_type': 'multimodal',
            'input_text': text,
            'input_image': image_path,
            'fusion_method': self.config.fusion_method,
            'device': self.device
        }
        
        try:
            # Extract features from both modalities
            text_features = self._extract_text_features(text)
            image_features = self._extract_image_features(image_path)
            
            # Fuse features
            if self.config.fusion_method == "attention":
                fused_features = self._fuse_features_attention(text_features, image_features)
            elif self.config.fusion_method == "concatenate":
                fused_features = self._fuse_features_concat(text_features, image_features)
            else:  # weighted
                fused_features = self._fuse_features_weighted(text_features, image_features)
            
            # Generate mesh from fused features
            mesh = self._generate_from_fused_features(fused_features, text, image_path)
            metadata['generator'] = 'multimodal_fusion'
            
        except Exception as e:
            print(f"⚠️ Multimodal generation failed: {e}, using text fallback")
            mesh, text_metadata = self.generate_from_text(text)
            metadata.update(text_metadata)
            metadata['generator'] = 'text_fallback'
            metadata['error'] = str(e)
        
        # Post-processing
        if self.config.enable_postprocessing:
            mesh = self._post_process_mesh(mesh)
        
        # Save if requested
        if output_path:
            self._save_mesh(mesh, output_path, metadata)
        
        metadata['vertices'] = len(mesh.vertices)
        metadata['faces'] = len(mesh.faces)
        
        return mesh, metadata
    
    def generate_variations(self, input_data: Union[str, Tuple[str, str]], 
                           num_variations: int = 4) -> List[Tuple[trimesh.Trimesh, Dict]]:
        """
        Generate multiple variations of the same input.
        
        Args:
            input_data: Text string or (text, image_path) tuple
            num_variations: Number of variations to generate
        
        Returns:
            List of (mesh, metadata) tuples
        """
        results = []
        
        for i in range(num_variations):
            print(f"Generating variation {i+1}/{num_variations}")
            
            if isinstance(input_data, str):
                # Text input
                mesh, metadata = self.generate_from_text(input_data)
            elif isinstance(input_data, tuple) and len(input_data) == 2:
                # Multimodal input
                text, image_path = input_data
                mesh, metadata = self.generate_from_multimodal(text, image_path)
            else:
                raise ValueError("Invalid input_data format")
            
            metadata['variation_id'] = i + 1
            results.append((mesh, metadata))
        
        return results
    
    def batch_generate(self, inputs: List[Union[str, Tuple[str, str]]], 
                      output_dir: str) -> List[Tuple[trimesh.Trimesh, Dict]]:
        """
        Generate multiple models in batch.
        
        Args:
            inputs: List of text strings or (text, image_path) tuples
            output_dir: Directory to save generated models
        
        Returns:
            List of (mesh, metadata) tuples
        """
        os.makedirs(output_dir, exist_ok=True)
        results = []
        
        for i, input_data in enumerate(inputs):
            print(f"Processing batch item {i+1}/{len(inputs)}")
            
            # Generate output path
            output_path = os.path.join(output_dir, f"batch_model_{i+1:03d}.{self.config.output_format}")
            
            if isinstance(input_data, str):
                mesh, metadata = self.generate_from_text(input_data, output_path)
            elif isinstance(input_data, tuple) and len(input_data) == 2:
                text, image_path = input_data
                mesh, metadata = self.generate_from_multimodal(text, image_path, output_path)
            else:
                print(f"⚠️ Skipping invalid input: {input_data}")
                continue
            
            metadata['batch_id'] = i + 1
            results.append((mesh, metadata))
        
        # Save batch metadata
        batch_metadata = {
            'total_models': len(results),
            'config': self.config.to_dict(),
            'models': [metadata for _, metadata in results]
        }
        
        with open(os.path.join(output_dir, "batch_metadata.json"), 'w') as f:
            json.dump(batch_metadata, f, indent=2)
        
        return results
    
    def _extract_text_features(self, text: str) -> torch.Tensor:
        """Extract features from text."""
        cache_key = f"text_{hash(text)}"
        
        if self._feature_cache and cache_key in self._feature_cache:
            return self._feature_cache[cache_key]
        
        try:
            if self.neural_text_generator:
                features = self.neural_text_generator.text_encoder.encode_text(text)
            else:
                # Create dummy features
                features = torch.randn(1, 128).to(self.device)
        except Exception:
            features = torch.randn(1, 128).to(self.device)
        
        if self._feature_cache:
            self._feature_cache[cache_key] = features
        
        return features
    
    def _extract_image_features(self, image_path: str) -> torch.Tensor:
        """Extract features from image."""
        cache_key = f"image_{hash(image_path)}"
        
        if self._feature_cache and cache_key in self._feature_cache:
            return self._feature_cache[cache_key]
        
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            image = image.resize((224, 224))
            
            # Convert to tensor
            image_tensor = torch.tensor(np.array(image)).permute(2, 0, 1).float() / 255.0
            image_tensor = image_tensor.unsqueeze(0).to(self.device)
            
            # Extract features
            with torch.no_grad():
                features = self.image_feature_extractor(image_tensor)
            
        except Exception as e:
            print(f"⚠️ Image feature extraction failed: {e}")
            features = torch.randn(1, 128).to(self.device)
        
        if self._feature_cache:
            self._feature_cache[cache_key] = features
        
        return features
    
    def _fuse_features_attention(self, text_features: torch.Tensor, image_features: torch.Tensor) -> torch.Tensor:
        """Fuse features using attention mechanism."""
        with torch.no_grad():
            fused = self.fusion_network(text_features, image_features)
        return fused
    
    def _fuse_features_concat(self, text_features: torch.Tensor, image_features: torch.Tensor) -> torch.Tensor:
        """Fuse features by concatenation."""
        return torch.cat([text_features, image_features], dim=-1)
    
    def _fuse_features_weighted(self, text_features: torch.Tensor, image_features: torch.Tensor, 
                               text_weight: float = 0.6) -> torch.Tensor:
        """Fuse features using weighted combination."""
        return text_weight * text_features + (1 - text_weight) * image_features
    
    def _generate_from_fused_features(self, fused_features: torch.Tensor, 
                                    text: str, image_path: str) -> trimesh.Trimesh:
        """Generate mesh from fused features."""
        # For now, use text generation as primary with image influence
        # In a full implementation, this would use the fused features directly
        
        try:
            if self.neural_text_generator:
                mesh = self.neural_text_generator.generate_from_text(text)
            else:
                mesh = create_procedural_fallback(text)
            
            # Apply image-influenced modifications
            mesh = self._apply_image_influence(mesh, image_path)
            
        except Exception:
            mesh = create_procedural_fallback(text)
        
        return mesh
    
    def _apply_image_influence(self, mesh: trimesh.Trimesh, image_path: str) -> trimesh.Trimesh:
        """Apply image-based modifications to mesh."""
        try:
            # Extract dominant colors from image
            image = Image.open(image_path).convert('RGB')
            image_np = np.array(image)
            
            # Get dominant color
            pixels = image_np.reshape(-1, 3)
            mean_color = np.mean(pixels, axis=0) / 255.0
            
            # Apply color to mesh
            if hasattr(mesh.visual, 'vertex_colors'):
                color_rgba = np.column_stack([mean_color, np.ones(len(mesh.vertices))])
                mesh.visual.vertex_colors = color_rgba * 255
            
        except Exception as e:
            print(f"⚠️ Image influence application failed: {e}")
        
        return mesh
    
    def _post_process_mesh(self, mesh: trimesh.Trimesh) -> trimesh.Trimesh:
        """Apply post-processing to improve mesh quality."""
        try:
            # Remove degenerate faces
            mesh.remove_degenerate_faces()
            
            # Remove duplicate faces
            mesh.remove_duplicate_faces()
            
            # Smooth if requested
            if self.config.mesh_quality == "high":
                mesh = mesh.smoothed()
            
            # Ensure manifold
            if not mesh.is_watertight:
                mesh.fill_holes()
            
        except Exception as e:
            print(f"⚠️ Post-processing failed: {e}")
        
        return mesh
    
    def _save_mesh(self, mesh: trimesh.Trimesh, output_path: str, metadata: Dict):
        """Save mesh with metadata."""
        # Save mesh
        mesh.export(output_path)
        
        # Save metadata
        metadata_path = output_path.replace(f'.{self.config.output_format}', '_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)


def main():
    """Demonstration of multimodal 3D generation."""
    print("Multimodal 3D Generation Demo")
    print("=" * 50)
    
    # Initialize generator with custom config
    config = GenerationConfig()
    config.text_method = "neural"
    config.image_method = "depth_estimation"
    config.mesh_quality = "medium"
    
    generator = MultiModal3DGenerator(config)
    
    # Create test data
    test_prompts = [
        "a futuristic robot with metallic armor",
        "a vintage wooden chair",
        "a crystal formation with sharp edges",
        "a smooth ceramic vase"
    ]
    
    print("\n🔤 Text-to-3D Generation:")
    print("-" * 30)
    
    for i, prompt in enumerate(test_prompts):
        print(f"\nPrompt {i+1}: '{prompt}'")
        try:
            mesh, metadata = generator.generate_from_text(
                prompt, 
                output_path=f"multimodal_text_{i+1}.obj"
            )
            print(f"✅ Generated: {metadata['vertices']} vertices, {metadata['faces']} faces")
            print(f"   Method: {metadata['generator']}")
        except Exception as e:
            print(f"❌ Failed: {e}")
    
    # Test batch generation
    print(f"\n📦 Batch Generation:")
    print("-" * 30)
    
    batch_inputs = test_prompts[:2]  # Use first 2 prompts
    
    try:
        results = generator.batch_generate(batch_inputs, "batch_output")
        print(f"✅ Generated {len(results)} models in batch")
    except Exception as e:
        print(f"❌ Batch generation failed: {e}")
    
    print("\n🎉 Demo completed!")


if __name__ == "__main__":
    main()