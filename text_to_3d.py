"""
Text-to-3D Model Generation System

This module implements a complete pipeline for generating 3D models from text descriptions.
It includes text processing, feature extraction, and 3D model generation algorithms.
"""

import numpy as np
import trimesh
import re
from typing import Dict, List, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.spatial.distance import cosine
import noise
import math


class TextProcessor:
    """Processes text input and extracts 3D modeling features."""
    
    def __init__(self):
        self.shape_keywords = {
            'cube': {'primitive': 'box', 'complexity': 0.1},
            'box': {'primitive': 'box', 'complexity': 0.1},
            'sphere': {'primitive': 'sphere', 'complexity': 0.2},
            'ball': {'primitive': 'sphere', 'complexity': 0.2},
            'cylinder': {'primitive': 'cylinder', 'complexity': 0.3},
            'cone': {'primitive': 'cone', 'complexity': 0.3},
            'pyramid': {'primitive': 'cone', 'complexity': 0.3},
            'torus': {'primitive': 'torus', 'complexity': 0.4},
            'ring': {'primitive': 'torus', 'complexity': 0.4},
            'plane': {'primitive': 'plane', 'complexity': 0.1},
            'surface': {'primitive': 'plane', 'complexity': 0.1}
        }
        
        self.size_keywords = {
            'tiny': 0.2, 'small': 0.5, 'medium': 1.0, 'large': 2.0, 'huge': 3.0,
            'thin': 0.3, 'thick': 1.5, 'wide': 2.0, 'narrow': 0.4
        }
        
        self.color_keywords = {
            'red': [1.0, 0.0, 0.0], 'green': [0.0, 1.0, 0.0], 'blue': [0.0, 0.0, 1.0],
            'yellow': [1.0, 1.0, 0.0], 'purple': [1.0, 0.0, 1.0], 'cyan': [0.0, 1.0, 1.0],
            'white': [1.0, 1.0, 1.0], 'black': [0.0, 0.0, 0.0], 'gray': [0.5, 0.5, 0.5],
            'orange': [1.0, 0.5, 0.0], 'pink': [1.0, 0.7, 0.7], 'brown': [0.6, 0.3, 0.1]
        }
        
        self.texture_keywords = {
            'smooth': 0.0, 'rough': 0.8, 'bumpy': 0.6, 'textured': 0.7,
            'metallic': 0.2, 'matte': 0.9, 'glossy': 0.1
        }
    
    def parse_text(self, text: str) -> Dict:
        """Parse text input and extract 3D modeling parameters."""
        text = text.lower().strip()
        
        features = {
            'primitive': 'box',
            'scale': [1.0, 1.0, 1.0],
            'color': [0.7, 0.7, 0.7],
            'roughness': 0.5,
            'complexity': 0.3,
            'deformation': 0.0,
            'noise_scale': 0.0
        }
        
        # Extract shape information
        for keyword, params in self.shape_keywords.items():
            if keyword in text:
                features['primitive'] = params['primitive']
                features['complexity'] = params['complexity']
                break
        
        # Extract size information
        scale_factor = 1.0
        for keyword, factor in self.size_keywords.items():
            if keyword in text:
                scale_factor = factor
                break
        
        # Handle specific dimensional keywords
        if 'tall' in text or 'height' in text:
            features['scale'] = [scale_factor, scale_factor * 2.0, scale_factor]
        elif 'flat' in text or 'thin' in text:
            features['scale'] = [scale_factor, scale_factor * 0.2, scale_factor]
        elif 'long' in text:
            features['scale'] = [scale_factor * 2.0, scale_factor, scale_factor]
        else:
            features['scale'] = [scale_factor, scale_factor, scale_factor]
        
        # Extract color information
        for keyword, color in self.color_keywords.items():
            if keyword in text:
                features['color'] = color
                break
        
        # Extract texture information
        for keyword, roughness in self.texture_keywords.items():
            if keyword in text:
                features['roughness'] = roughness
                break
        
        # Extract complexity modifiers
        if 'complex' in text or 'detailed' in text or 'intricate' in text:
            features['complexity'] += 0.3
            features['noise_scale'] = 0.2
        elif 'simple' in text or 'basic' in text or 'plain' in text:
            features['complexity'] = max(0.1, features['complexity'] - 0.2)
        
        if 'twisted' in text or 'bent' in text or 'curved' in text:
            features['deformation'] = 0.5
        
        if 'bumpy' in text or 'rough' in text:
            features['noise_scale'] = 0.3
        
        return features


class GeometryGenerator:
    """Generates 3D geometry based on extracted features."""
    
    def __init__(self):
        self.resolution = 32
    
    def create_primitive(self, primitive_type: str, scale: List[float]) -> trimesh.Trimesh:
        """Create basic primitive shapes."""
        if primitive_type == 'box':
            mesh = trimesh.creation.box(extents=scale)
        elif primitive_type == 'sphere':
            radius = sum(scale) / 3.0
            mesh = trimesh.creation.icosphere(subdivisions=2, radius=radius)
        elif primitive_type == 'cylinder':
            mesh = trimesh.creation.cylinder(radius=scale[0], height=scale[1])
        elif primitive_type == 'cone':
            mesh = trimesh.creation.cone(radius=scale[0], height=scale[1])
        elif primitive_type == 'torus':
            mesh = trimesh.creation.torus(major_radius=scale[0], minor_radius=scale[0] * 0.3)
        elif primitive_type == 'plane':
            mesh = trimesh.creation.box(extents=[scale[0], 0.1, scale[2]])
        else:
            mesh = trimesh.creation.box(extents=scale)
        
        return mesh
    
    def apply_deformation(self, mesh: trimesh.Trimesh, deformation_factor: float) -> trimesh.Trimesh:
        """Apply deformation to the mesh."""
        if deformation_factor == 0:
            return mesh
        
        vertices = mesh.vertices.copy()
        for i, vertex in enumerate(vertices):
            x, y, z = vertex
            # Apply twisted deformation
            angle = deformation_factor * y * 0.5
            cos_a, sin_a = math.cos(angle), math.sin(angle)
            new_x = x * cos_a - z * sin_a
            new_z = x * sin_a + z * cos_a
            vertices[i] = [new_x, y, new_z]
        
        return trimesh.Trimesh(vertices=vertices, faces=mesh.faces)
    
    def apply_noise(self, mesh: trimesh.Trimesh, noise_scale: float, complexity: float) -> trimesh.Trimesh:
        """Apply procedural noise to create surface detail."""
        if noise_scale == 0:
            return mesh
        
        vertices = mesh.vertices.copy()
        normals = mesh.vertex_normals
        
        for i, (vertex, normal) in enumerate(zip(vertices, normals)):
            # Generate Perlin noise
            noise_value = noise.pnoise3(
                vertex[0] * complexity * 10,
                vertex[1] * complexity * 10,
                vertex[2] * complexity * 10,
                octaves=3,
                persistence=0.5,
                lacunarity=2.0
            )
            
            # Apply noise along normal direction
            displacement = normal * noise_value * noise_scale
            vertices[i] = vertex + displacement
        
        return trimesh.Trimesh(vertices=vertices, faces=mesh.faces)
    
    def add_complexity(self, mesh: trimesh.Trimesh, complexity: float) -> trimesh.Trimesh:
        """Add geometric complexity through subdivision and detail."""
        if complexity > 0.5:
            # Subdivide mesh for more detail
            mesh = mesh.subdivide()
        
        if complexity > 0.7:
            # Add more subdivision
            mesh = mesh.subdivide()
        
        return mesh


class ModelExporter:
    """Handles exporting 3D models to various formats."""
    
    @staticmethod
    def export_obj(mesh: trimesh.Trimesh, filepath: str, color: List[float] = None):
        """Export mesh to OBJ format."""
        if color:
            mesh.visual.vertex_colors = np.tile(color + [1.0], (len(mesh.vertices), 1))
        
        mesh.export(filepath)
    
    @staticmethod
    def export_stl(mesh: trimesh.Trimesh, filepath: str):
        """Export mesh to STL format."""
        mesh.export(filepath)
    
    @staticmethod
    def export_ply(mesh: trimesh.Trimesh, filepath: str, color: List[float] = None):
        """Export mesh to PLY format."""
        if color:
            mesh.visual.vertex_colors = np.tile(color + [1.0], (len(mesh.vertices), 1))
        
        mesh.export(filepath)
    
    @staticmethod
    def export_glb(mesh: trimesh.Trimesh, filepath: str, color: List[float] = None):
        """Export mesh to GLB format."""
        if color:
            mesh.visual.vertex_colors = np.tile(color + [1.0], (len(mesh.vertices), 1))
        
        mesh.export(filepath)


class TextTo3DGenerator:
    """Main class that orchestrates the text-to-3D generation pipeline."""
    
    def __init__(self):
        self.text_processor = TextProcessor()
        self.geometry_generator = GeometryGenerator()
        self.model_exporter = ModelExporter()
    
    def generate(self, text_prompt: str, output_path: str = None, format: str = 'obj') -> trimesh.Trimesh:
        """
        Generate a 3D model from text description.
        
        Args:
            text_prompt: Text description of the 3D model
            output_path: Path to save the generated model
            format: Export format ('obj', 'stl', 'ply', 'glb')
        
        Returns:
            Generated trimesh.Trimesh object
        """
        # Step 1: Process text and extract features
        features = self.text_processor.parse_text(text_prompt)
        
        # Step 2: Generate base geometry
        mesh = self.geometry_generator.create_primitive(
            features['primitive'], 
            features['scale']
        )
        
        # Step 3: Apply complexity
        mesh = self.geometry_generator.add_complexity(mesh, features['complexity'])
        
        # Step 4: Apply deformations
        mesh = self.geometry_generator.apply_deformation(mesh, features['deformation'])
        
        # Step 5: Apply surface details
        mesh = self.geometry_generator.apply_noise(
            mesh, 
            features['noise_scale'], 
            features['complexity']
        )
        
        # Step 6: Export if path provided
        if output_path:
            if format == 'obj':
                self.model_exporter.export_obj(mesh, output_path, features['color'])
            elif format == 'stl':
                self.model_exporter.export_stl(mesh, output_path)
            elif format == 'ply':
                self.model_exporter.export_ply(mesh, output_path, features['color'])
            elif format == 'glb':
                self.model_exporter.export_glb(mesh, output_path, features['color'])
            else:
                raise ValueError(f"Unsupported format: {format}")
        
        return mesh
    
    def batch_generate(self, text_prompts: List[str], output_dir: str, format: str = 'obj') -> List[trimesh.Trimesh]:
        """Generate multiple 3D models from a list of text prompts."""
        import os
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        meshes = []
        for i, prompt in enumerate(text_prompts):
            output_path = os.path.join(output_dir, f"model_{i:03d}.{format}")
            mesh = self.generate(prompt, output_path, format)
            meshes.append(mesh)
        
        return meshes
    
    def get_model_info(self, mesh: trimesh.Trimesh) -> Dict:
        """Get information about the generated model."""
        return {
            'vertices': len(mesh.vertices),
            'faces': len(mesh.faces),
            'volume': mesh.volume,
            'surface_area': mesh.area,
            'bounds': mesh.bounds.tolist(),
            'center_mass': mesh.center_mass.tolist(),
            'is_watertight': mesh.is_watertight,
            'is_winding_consistent': mesh.is_winding_consistent
        }


def main():
    """Example usage of the Text-to-3D system."""
    generator = TextTo3DGenerator()
    
    # Example prompts
    prompts = [
        "a red cube",
        "a large blue sphere",
        "a tall thin cylinder",
        "a complex rough sphere with bumpy surface",
        "a twisted green cone",
        "a small metallic torus"
    ]
    
    print("Generating 3D models from text prompts...")
    
    for i, prompt in enumerate(prompts):
        print(f"\nGenerating: '{prompt}'")
        
        # Generate model
        mesh = generator.generate(
            prompt, 
            output_path=f"output_model_{i}.obj",
            format='obj'
        )
        
        # Print model information
        info = generator.get_model_info(mesh)
        print(f"  Vertices: {info['vertices']}")
        print(f"  Faces: {info['faces']}")
        print(f"  Volume: {info['volume']:.3f}")
        print(f"  Surface Area: {info['surface_area']:.3f}")
        print(f"  Watertight: {info['is_watertight']}")
    
    print(f"\nGenerated {len(prompts)} models successfully!")


if __name__ == "__main__":
    main()