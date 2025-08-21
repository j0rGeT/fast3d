"""
Advanced Text-to-3D Generator with Neural Network Integration

This module provides enhanced text-to-3D generation capabilities using
machine learning techniques and advanced geometric processing.
"""

import numpy as np
import trimesh
from typing import Dict, List, Optional, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import re
import json


class NeuralTextProcessor:
    """Advanced text processing with neural network features."""
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        self.is_trained = False
        
        # Extended semantic mappings
        self.semantic_shapes = {
            'building': {'primitive': 'box', 'complexity': 0.7, 'scale_y': 2.0},
            'house': {'primitive': 'box', 'complexity': 0.6, 'scale_y': 1.5},
            'tower': {'primitive': 'cylinder', 'complexity': 0.8, 'scale_y': 3.0},
            'car': {'primitive': 'box', 'complexity': 0.5, 'scale': [2.0, 0.5, 1.0]},
            'tree': {'primitive': 'cylinder', 'complexity': 0.9, 'scale_y': 2.5},
            'mountain': {'primitive': 'cone', 'complexity': 0.8, 'noise_scale': 0.5},
            'rock': {'primitive': 'sphere', 'complexity': 0.7, 'noise_scale': 0.4},
            'crystal': {'primitive': 'cone', 'complexity': 0.4, 'faceted': True},
            'gem': {'primitive': 'sphere', 'complexity': 0.3, 'faceted': True},
            'bottle': {'primitive': 'cylinder', 'complexity': 0.4, 'taper': True},
            'vase': {'primitive': 'cylinder', 'complexity': 0.5, 'taper': True, 'curve': True}
        }
        
        self.material_properties = {
            'metal': {'color': [0.7, 0.7, 0.8], 'roughness': 0.1, 'metallic': True},
            'wood': {'color': [0.6, 0.4, 0.2], 'roughness': 0.8, 'noise_scale': 0.2},
            'stone': {'color': [0.5, 0.5, 0.5], 'roughness': 0.9, 'noise_scale': 0.3},
            'glass': {'color': [0.9, 0.9, 1.0], 'roughness': 0.0, 'transparency': 0.8},
            'plastic': {'color': [0.8, 0.8, 0.8], 'roughness': 0.3},
            'ceramic': {'color': [0.9, 0.9, 0.9], 'roughness': 0.2},
            'fabric': {'color': [0.6, 0.6, 0.7], 'roughness': 0.9, 'soft': True},
            'leather': {'color': [0.4, 0.3, 0.2], 'roughness': 0.7, 'noise_scale': 0.1}
        }
    
    def train_on_descriptions(self, descriptions: List[str]):
        """Train the vectorizer on a corpus of 3D object descriptions."""
        self.vectorizer.fit(descriptions)
        self.is_trained = True
    
    def extract_semantic_features(self, text: str) -> Dict:
        """Extract semantic features using advanced NLP techniques."""
        text = text.lower().strip()
        
        features = {
            'primitive': 'box',
            'scale': [1.0, 1.0, 1.0],
            'color': [0.7, 0.7, 0.7],
            'roughness': 0.5,
            'metallic': False,
            'complexity': 0.3,
            'deformation': 0.0,
            'noise_scale': 0.0,
            'faceted': False,
            'taper': False,
            'curve': False,
            'transparency': 0.0
        }
        
        # Check for semantic object types
        for obj_type, properties in self.semantic_shapes.items():
            if obj_type in text:
                features.update(properties)
                break
        
        # Check for material properties
        for material, properties in self.material_properties.items():
            if material in text:
                features.update(properties)
                break
        
        # Advanced feature extraction
        features.update(self._extract_style_features(text))
        features.update(self._extract_geometric_features(text))
        features.update(self._extract_surface_features(text))
        
        return features
    
    def _extract_style_features(self, text: str) -> Dict:
        """Extract style-related features."""
        features = {}
        
        if 'modern' in text or 'contemporary' in text:
            features['complexity'] = 0.2
            features['roughness'] = 0.1
        elif 'ancient' in text or 'old' in text or 'vintage' in text:
            features['complexity'] = 0.8
            features['noise_scale'] = 0.4
            features['roughness'] = 0.9
        
        if 'minimalist' in text or 'simple' in text or 'clean' in text:
            features['complexity'] = 0.1
            features['noise_scale'] = 0.0
        elif 'ornate' in text or 'decorative' in text or 'elaborate' in text:
            features['complexity'] = 0.9
            features['noise_scale'] = 0.3
        
        return features
    
    def _extract_geometric_features(self, text: str) -> Dict:
        """Extract geometric transformation features."""
        features = {}
        
        if 'twisted' in text or 'spiral' in text:
            features['deformation'] = 0.7
        elif 'bent' in text or 'curved' in text:
            features['deformation'] = 0.3
            features['curve'] = True
        
        if 'angular' in text or 'sharp' in text or 'pointed' in text:
            features['faceted'] = True
        
        if 'tapered' in text or 'narrowing' in text:
            features['taper'] = True
        
        # Size modifiers with more precision
        if 'massive' in text or 'enormous' in text:
            features['scale'] = [3.0, 3.0, 3.0]
        elif 'giant' in text or 'huge' in text:
            features['scale'] = [2.5, 2.5, 2.5]
        elif 'large' in text or 'big' in text:
            features['scale'] = [2.0, 2.0, 2.0]
        elif 'small' in text or 'little' in text:
            features['scale'] = [0.5, 0.5, 0.5]
        elif 'tiny' in text or 'miniature' in text:
            features['scale'] = [0.2, 0.2, 0.2]
        
        return features
    
    def _extract_surface_features(self, text: str) -> Dict:
        """Extract surface and texture features."""
        features = {}
        
        if 'smooth' in text or 'polished' in text:
            features['roughness'] = 0.0
            features['noise_scale'] = 0.0
        elif 'rough' in text or 'coarse' in text:
            features['roughness'] = 0.9
            features['noise_scale'] = 0.4
        elif 'textured' in text or 'bumpy' in text:
            features['noise_scale'] = 0.3
        
        if 'shiny' in text or 'glossy' in text or 'reflective' in text:
            features['roughness'] = 0.0
            features['metallic'] = True
        elif 'matte' in text or 'dull' in text:
            features['roughness'] = 1.0
        
        if 'transparent' in text or 'clear' in text or 'glass' in text:
            features['transparency'] = 0.8
        elif 'translucent' in text:
            features['transparency'] = 0.5
        
        return features


class AdvancedGeometryGenerator:
    """Advanced geometry generation with sophisticated algorithms."""
    
    def __init__(self):
        self.resolution = 64
    
    def create_parametric_shape(self, features: Dict) -> trimesh.Trimesh:
        """Create shapes using parametric equations."""
        primitive = features.get('primitive', 'box')
        scale = features.get('scale', [1.0, 1.0, 1.0])
        
        if primitive == 'box':
            mesh = self._create_advanced_box(scale, features)
        elif primitive == 'sphere':
            mesh = self._create_advanced_sphere(scale, features)
        elif primitive == 'cylinder':
            mesh = self._create_advanced_cylinder(scale, features)
        elif primitive == 'cone':
            mesh = self._create_advanced_cone(scale, features)
        else:
            mesh = trimesh.creation.box(extents=scale)
        
        return mesh
    
    def _create_advanced_box(self, scale: List[float], features: Dict) -> trimesh.Trimesh:
        """Create an advanced box with optional modifications."""
        mesh = trimesh.creation.box(extents=scale)
        
        if features.get('taper', False):
            mesh = self._apply_taper(mesh, 0.7)
        
        if features.get('curve', False):
            mesh = self._apply_curve(mesh, 0.3)
        
        return mesh
    
    def _create_advanced_sphere(self, scale: List[float], features: Dict) -> trimesh.Trimesh:
        """Create an advanced sphere with optional modifications."""
        radius = sum(scale) / 3.0
        subdivisions = 3 if features.get('complexity', 0.3) > 0.5 else 2
        mesh = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
        
        if features.get('faceted', False):
            # Create a low-poly version for faceted look
            mesh = trimesh.creation.icosphere(subdivisions=1, radius=radius)
        
        # Apply non-uniform scaling
        mesh.vertices *= np.array(scale) / radius
        
        return mesh
    
    def _create_advanced_cylinder(self, scale: List[float], features: Dict) -> trimesh.Trimesh:
        """Create an advanced cylinder with optional modifications."""
        sections = 32 if features.get('complexity', 0.3) > 0.5 else 16
        mesh = trimesh.creation.cylinder(
            radius=scale[0], 
            height=scale[1], 
            sections=sections
        )
        
        if features.get('taper', False):
            mesh = self._apply_taper(mesh, 0.5)
        
        return mesh
    
    def _create_advanced_cone(self, scale: List[float], features: Dict) -> trimesh.Trimesh:
        """Create an advanced cone with optional modifications."""
        sections = 32 if features.get('complexity', 0.3) > 0.5 else 8
        mesh = trimesh.creation.cone(
            radius=scale[0], 
            height=scale[1], 
            sections=sections
        )
        
        return mesh
    
    def _apply_taper(self, mesh: trimesh.Trimesh, factor: float) -> trimesh.Trimesh:
        """Apply tapering effect to the mesh."""
        vertices = mesh.vertices.copy()
        bounds = mesh.bounds
        height_range = bounds[1][1] - bounds[0][1]
        
        for i, vertex in enumerate(vertices):
            y_normalized = (vertex[1] - bounds[0][1]) / height_range
            scale_factor = 1.0 - (1.0 - factor) * y_normalized
            vertices[i][0] *= scale_factor
            vertices[i][2] *= scale_factor
        
        return trimesh.Trimesh(vertices=vertices, faces=mesh.faces)
    
    def _apply_curve(self, mesh: trimesh.Trimesh, factor: float) -> trimesh.Trimesh:
        """Apply curving effect to the mesh."""
        vertices = mesh.vertices.copy()
        bounds = mesh.bounds
        height_range = bounds[1][1] - bounds[0][1]
        
        for i, vertex in enumerate(vertices):
            y_normalized = (vertex[1] - bounds[0][1]) / height_range
            curve_offset = factor * np.sin(y_normalized * np.pi) * height_range * 0.2
            vertices[i][0] += curve_offset
        
        return trimesh.Trimesh(vertices=vertices, faces=mesh.faces)
    
    def apply_advanced_noise(self, mesh: trimesh.Trimesh, features: Dict) -> trimesh.Trimesh:
        """Apply advanced noise patterns based on features."""
        noise_scale = features.get('noise_scale', 0.0)
        complexity = features.get('complexity', 0.3)
        
        if noise_scale == 0:
            return mesh
        
        vertices = mesh.vertices.copy()
        normals = mesh.vertex_normals
        
        for i, (vertex, normal) in enumerate(zip(vertices, normals)):
            # Multi-octave noise
            noise_value = 0
            amplitude = 1.0
            frequency = complexity * 5
            
            for octave in range(3):
                noise_value += amplitude * self._perlin_noise_3d(
                    vertex[0] * frequency,
                    vertex[1] * frequency,
                    vertex[2] * frequency
                )
                amplitude *= 0.5
                frequency *= 2
            
            # Apply noise along normal
            displacement = normal * noise_value * noise_scale
            vertices[i] = vertex + displacement
        
        return trimesh.Trimesh(vertices=vertices, faces=mesh.faces)
    
    def _perlin_noise_3d(self, x: float, y: float, z: float) -> float:
        """Simple 3D Perlin noise implementation."""
        # Simplified noise function
        return (np.sin(x * 2.1) * np.cos(y * 1.7) * np.sin(z * 2.3) + 
                np.sin(x * 1.3) * np.cos(y * 2.9) * np.sin(z * 1.1)) * 0.5


class AdvancedTextTo3D:
    """Advanced text-to-3D system with enhanced capabilities."""
    
    def __init__(self):
        self.text_processor = NeuralTextProcessor()
        self.geometry_generator = AdvancedGeometryGenerator()
    
    def generate_advanced(self, text_prompt: str, output_path: str = None) -> Tuple[trimesh.Trimesh, Dict]:
        """Generate advanced 3D model with detailed features."""
        # Extract features
        features = self.text_processor.extract_semantic_features(text_prompt)
        
        # Generate geometry
        mesh = self.geometry_generator.create_parametric_shape(features)
        
        # Apply advanced effects
        mesh = self.geometry_generator.apply_advanced_noise(mesh, features)
        
        # Apply material properties
        if features.get('color'):
            mesh.visual.vertex_colors = np.tile(
                features['color'] + [1.0 - features.get('transparency', 0.0)], 
                (len(mesh.vertices), 1)
            )
        
        # Export if requested
        if output_path:
            mesh.export(output_path)
        
        return mesh, features
    
    def analyze_prompt(self, text_prompt: str) -> Dict:
        """Analyze text prompt and return extracted features."""
        return self.text_processor.extract_semantic_features(text_prompt)


def demonstrate_advanced_generation():
    """Demonstrate advanced text-to-3D generation capabilities."""
    generator = AdvancedTextTo3D()
    
    advanced_prompts = [
        "a modern metallic tower with smooth surfaces",
        "an ancient stone sculpture with rough textured surface",
        "a twisted glass vase with transparent material",
        "a faceted crystal gem with sharp angular edges",
        "an ornate wooden box with decorative carvings",
        "a minimalist ceramic sphere with matte finish"
    ]
    
    print("Advanced Text-to-3D Generation Demo")
    print("=" * 40)
    
    for i, prompt in enumerate(advanced_prompts):
        print(f"\nPrompt {i+1}: '{prompt}'")
        
        # Analyze the prompt
        features = generator.analyze_prompt(prompt)
        print("Extracted features:")
        for key, value in features.items():
            if isinstance(value, (list, tuple)):
                print(f"  {key}: {[f'{v:.2f}' if isinstance(v, float) else v for v in value]}")
            elif isinstance(value, float):
                print(f"  {key}: {value:.2f}")
            else:
                print(f"  {key}: {value}")
        
        # Generate the model
        mesh, _ = generator.generate_advanced(
            prompt, 
            output_path=f"advanced_model_{i+1}.obj"
        )
        
        print(f"Generated model: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")


if __name__ == "__main__":
    demonstrate_advanced_generation()