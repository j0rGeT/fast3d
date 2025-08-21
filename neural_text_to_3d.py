"""
Neural Text-to-3D Generation System

This module implements deep learning-based text-to-3D generation using 
neural implicit representations, diffusion models, and transformer architectures.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import trimesh
from typing import Dict, List, Tuple, Optional, Union
from transformers import CLIPTextModel, CLIPTokenizer, AutoTokenizer, AutoModel
import open3d as o3d
import mcubes
from scipy.spatial.distance import cdist
import math


class TextEncoder(nn.Module):
    """Neural text encoder using CLIP for semantic understanding."""
    
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        super().__init__()
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
        self.text_model = CLIPTextModel.from_pretrained(model_name)
        self.embed_dim = self.text_model.config.hidden_size
        
        # Additional layers for 3D-specific features
        self.feature_projector = nn.Sequential(
            nn.Linear(self.embed_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )
    
    def encode_text(self, text: str) -> torch.Tensor:
        """Encode text into feature vector."""
        inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        
        with torch.no_grad():
            outputs = self.text_model(**inputs)
            # Use pooled output (CLS token)
            text_features = outputs.pooler_output
        
        # Project to 3D-specific feature space
        features_3d = self.feature_projector(text_features)
        return features_3d


class NeRFDecoder(nn.Module):
    """Neural Radiance Field decoder for 3D shape generation."""
    
    def __init__(self, input_dim: int = 128, hidden_dim: int = 256):
        super().__init__()
        
        # Positional encoding
        self.pos_enc_dim = 60  # 3 * 2 * 10 (xyz * sin/cos * frequencies)
        
        # Neural network layers
        self.input_layer = nn.Linear(self.pos_enc_dim + input_dim, hidden_dim)
        
        self.hidden_layers = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(6)
        ])
        
        # Skip connection layer
        self.skip_layer = nn.Linear(hidden_dim + self.pos_enc_dim + input_dim, hidden_dim)
        
        # Output layers
        self.density_head = nn.Linear(hidden_dim, 1)
        self.color_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 3),
            nn.Sigmoid()
        )
    
    def positional_encoding(self, coords: torch.Tensor, num_freqs: int = 10) -> torch.Tensor:
        """Apply positional encoding to coordinates."""
        encoding = []
        for freq in range(num_freqs):
            for func in [torch.sin, torch.cos]:
                encoding.append(func(coords * (2.0 ** freq)))
        return torch.cat(encoding, dim=-1)
    
    def forward(self, coords: torch.Tensor, text_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through NeRF decoder.
        
        Args:
            coords: 3D coordinates (batch_size, num_points, 3)
            text_features: Text features (batch_size, feature_dim)
        
        Returns:
            density: Density values (batch_size, num_points, 1)
            color: RGB colors (batch_size, num_points, 3)
        """
        batch_size, num_points, _ = coords.shape
        
        # Positional encoding
        pos_enc = self.positional_encoding(coords)
        
        # Expand text features to match coordinates
        text_features_expanded = text_features.unsqueeze(1).expand(-1, num_points, -1)
        
        # Concatenate inputs
        x = torch.cat([pos_enc, text_features_expanded], dim=-1)
        
        # Forward pass
        x = F.relu(self.input_layer(x))
        
        # Hidden layers with skip connection
        for i, layer in enumerate(self.hidden_layers):
            if i == 3:  # Skip connection at middle layer
                x = F.relu(self.skip_layer(torch.cat([x, pos_enc, text_features_expanded], dim=-1)))
            else:
                x = F.relu(layer(x))
        
        # Output heads
        density = torch.sigmoid(self.density_head(x))
        color = self.color_head(x)
        
        return density, color


class VoxelGrid:
    """3D voxel grid for efficient sampling and mesh extraction."""
    
    def __init__(self, resolution: int = 64, bounds: Tuple[float, float] = (-1.0, 1.0)):
        self.resolution = resolution
        self.bounds = bounds
        self.voxel_size = (bounds[1] - bounds[0]) / resolution
        
    def generate_coordinates(self) -> torch.Tensor:
        """Generate 3D coordinate grid."""
        coords = torch.linspace(self.bounds[0], self.bounds[1], self.resolution)
        x, y, z = torch.meshgrid(coords, coords, coords, indexing='ij')
        coordinates = torch.stack([x, y, z], dim=-1)
        return coordinates.reshape(-1, 3)
    
    def coordinates_to_voxels(self, coords: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """Convert coordinates and values back to voxel grid."""
        voxel_grid = values.reshape(self.resolution, self.resolution, self.resolution)
        return voxel_grid


class DiffusionShapeGenerator(nn.Module):
    """Diffusion model for shape generation in latent space."""
    
    def __init__(self, latent_dim: int = 128, timesteps: int = 1000):
        super().__init__()
        self.latent_dim = latent_dim
        self.timesteps = timesteps
        
        # U-Net like architecture for denoising
        self.time_embedding = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, latent_dim)
        )
        
        self.denoising_net = nn.Sequential(
            nn.Linear(latent_dim * 2, 512),  # latent + time embedding
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, latent_dim)
        )
    
    def time_encoding(self, t: torch.Tensor) -> torch.Tensor:
        """Sinusoidal time encoding."""
        half_dim = 64
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim) * -embeddings)
        embeddings = t[:, None] * embeddings[None, :]
        embeddings = torch.cat([torch.sin(embeddings), torch.cos(embeddings)], dim=-1)
        return embeddings
    
    def forward(self, x: torch.Tensor, t: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        Denoising step for diffusion.
        
        Args:
            x: Noisy latent (batch_size, latent_dim)
            t: Time step (batch_size,)
            condition: Text condition (batch_size, condition_dim)
        """
        # Time embedding
        t_emb = self.time_encoding(t)
        t_emb = self.time_embedding(t_emb)
        
        # Combine with condition and noisy input
        combined = torch.cat([x + condition, t_emb], dim=-1)
        
        # Predict noise
        noise_pred = self.denoising_net(combined)
        return noise_pred
    
    def sample(self, text_features: torch.Tensor, num_steps: int = 50) -> torch.Tensor:
        """Sample from diffusion model given text condition."""
        batch_size = text_features.shape[0]
        
        # Start with random noise
        x = torch.randn(batch_size, self.latent_dim)
        
        # Reverse diffusion process
        for i in reversed(range(0, self.timesteps, self.timesteps // num_steps)):
            t = torch.full((batch_size,), i, dtype=torch.long)
            
            with torch.no_grad():
                # Predict noise
                noise_pred = self.forward(x, t, text_features)
                
                # Remove predicted noise
                alpha = 1.0 - i / self.timesteps
                beta = i / self.timesteps
                x = (x - beta * noise_pred) / math.sqrt(alpha)
                
                # Add some noise for non-final steps
                if i > 0:
                    noise = torch.randn_like(x) * 0.1
                    x = x + noise
        
        return x


class NeuralTextTo3D:
    """Complete neural text-to-3D generation system."""
    
    def __init__(self, device: str = "cpu"):
        self.device = device
        
        # Initialize components
        self.text_encoder = TextEncoder().to(device)
        self.nerf_decoder = NeRFDecoder().to(device)
        self.diffusion_generator = DiffusionShapeGenerator().to(device)
        self.voxel_grid = VoxelGrid(resolution=64)
        
        # Set to evaluation mode
        self.text_encoder.eval()
        self.nerf_decoder.eval()
        self.diffusion_generator.eval()
    
    def generate_from_text(self, text: str, resolution: int = 64) -> trimesh.Trimesh:
        """
        Generate 3D mesh from text description.
        
        Args:
            text: Text description
            resolution: Voxel grid resolution
        
        Returns:
            Generated mesh
        """
        # Encode text
        with torch.no_grad():
            text_features = self.text_encoder.encode_text(text)
            
            # Generate shape latent using diffusion
            shape_latent = self.diffusion_generator.sample(text_features)
            
            # Combine text features with shape latent
            combined_features = text_features + shape_latent
            
            # Generate voxel grid coordinates
            coords = self.voxel_grid.generate_coordinates().unsqueeze(0).to(self.device)
            
            # Query NeRF decoder
            density, color = self.nerf_decoder(coords, combined_features)
            
            # Convert to voxel grid
            density_grid = self.voxel_grid.coordinates_to_voxels(
                coords.squeeze(0), density.squeeze(0).squeeze(-1)
            ).cpu().numpy()
            
            color_grid = self.voxel_grid.coordinates_to_voxels(
                coords.squeeze(0), color.squeeze(0)
            ).cpu().numpy()
        
        # Extract mesh using marching cubes
        vertices, faces = mcubes.marching_cubes(density_grid, 0.5)
        
        # Scale vertices to world coordinates
        vertices = vertices * self.voxel_grid.voxel_size + self.voxel_grid.bounds[0]
        
        # Create mesh
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        
        # Add colors (sample from color grid)
        if mesh.vertices.shape[0] > 0:
            # Sample colors for vertices
            vertex_colors = self._sample_colors_for_vertices(mesh.vertices, color_grid)
            mesh.visual.vertex_colors = vertex_colors
        
        return mesh
    
    def _sample_colors_for_vertices(self, vertices: np.ndarray, color_grid: np.ndarray) -> np.ndarray:
        """Sample colors from color grid for mesh vertices."""
        resolution = color_grid.shape[0]
        
        # Normalize vertices to grid coordinates
        normalized_vertices = (vertices - self.voxel_grid.bounds[0]) / self.voxel_grid.voxel_size
        normalized_vertices = np.clip(normalized_vertices, 0, resolution - 1).astype(int)
        
        # Sample colors
        colors = []
        for vertex in normalized_vertices:
            x, y, z = vertex
            color = color_grid[x, y, z]
            colors.append([color[0], color[1], color[2], 1.0])  # RGBA
        
        return np.array(colors) * 255  # Convert to 0-255 range
    
    def generate_variations(self, text: str, num_variations: int = 4) -> List[trimesh.Trimesh]:
        """Generate multiple variations of the same text prompt."""
        meshes = []
        for _ in range(num_variations):
            mesh = self.generate_from_text(text)
            meshes.append(mesh)
        return meshes


class ShapeLatentSpace:
    """Manage latent space operations for shape generation."""
    
    def __init__(self, latent_dim: int = 128):
        self.latent_dim = latent_dim
        
    def interpolate_shapes(self, latent1: torch.Tensor, latent2: torch.Tensor, steps: int = 10) -> torch.Tensor:
        """Interpolate between two shape latents."""
        alphas = torch.linspace(0, 1, steps).view(-1, 1)
        interpolated = alphas * latent2 + (1 - alphas) * latent1
        return interpolated
    
    def add_shape_variation(self, latent: torch.Tensor, variation_strength: float = 0.1) -> torch.Tensor:
        """Add random variation to shape latent."""
        noise = torch.randn_like(latent) * variation_strength
        return latent + noise


def create_procedural_fallback(text: str) -> trimesh.Trimesh:
    """
    Fallback procedural generation when neural models are not available.
    This provides basic shape generation based on text parsing.
    """
    text = text.lower()
    
    # Basic shape detection
    if 'sphere' in text or 'ball' in text:
        mesh = trimesh.creation.icosphere(radius=1.0, subdivisions=2)
    elif 'cube' in text or 'box' in text:
        mesh = trimesh.creation.box(extents=[2.0, 2.0, 2.0])
    elif 'cylinder' in text:
        mesh = trimesh.creation.cylinder(radius=1.0, height=2.0)
    elif 'cone' in text or 'pyramid' in text:
        mesh = trimesh.creation.cone(radius=1.0, height=2.0)
    else:
        # Default to a modified sphere
        mesh = trimesh.creation.icosphere(radius=1.0, subdivisions=2)
    
    # Apply basic modifications based on text
    if 'large' in text or 'big' in text:
        mesh.apply_scale(2.0)
    elif 'small' in text or 'tiny' in text:
        mesh.apply_scale(0.5)
    
    if 'tall' in text:
        mesh.apply_scale([1.0, 2.0, 1.0])
    elif 'flat' in text:
        mesh.apply_scale([1.0, 0.3, 1.0])
    
    # Add color based on text
    color = [0.7, 0.7, 0.7, 1.0]  # Default gray
    if 'red' in text:
        color = [1.0, 0.0, 0.0, 1.0]
    elif 'blue' in text:
        color = [0.0, 0.0, 1.0, 1.0]
    elif 'green' in text:
        color = [0.0, 1.0, 0.0, 1.0]
    elif 'yellow' in text:
        color = [1.0, 1.0, 0.0, 1.0]
    
    if hasattr(mesh.visual, 'vertex_colors'):
        mesh.visual.vertex_colors = np.tile(np.array(color) * 255, (len(mesh.vertices), 1))
    
    return mesh


def main():
    """Demonstration of neural text-to-3D generation."""
    print("Neural Text-to-3D Generation Demo")
    print("=" * 40)
    
    # Check if CUDA is available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    try:
        # Initialize neural generator
        neural_generator = NeuralTextTo3D(device=device)
        
        test_prompts = [
            "a detailed spaceship with metallic hull",
            "an ancient castle with stone towers",
            "a modern car with sleek design",
            "a fantasy dragon with scales",
            "a futuristic robot with joints"
        ]
        
        print("\nGenerating 3D models from text...")
        
        for i, prompt in enumerate(test_prompts):
            print(f"\nPrompt {i+1}: '{prompt}'")
            
            try:
                # Try neural generation
                mesh = neural_generator.generate_from_text(prompt)
                print(f"  ✅ Neural generation: {len(mesh.vertices)} vertices")
                
                # Save mesh
                output_path = f"neural_output_{i+1}.obj"
                mesh.export(output_path)
                print(f"  💾 Saved: {output_path}")
                
            except Exception as e:
                print(f"  ⚠️ Neural generation failed: {e}")
                print("  🔄 Using procedural fallback...")
                
                # Use procedural fallback
                mesh = create_procedural_fallback(prompt)
                output_path = f"fallback_output_{i+1}.obj"
                mesh.export(output_path)
                print(f"  💾 Saved: {output_path}")
    
    except Exception as e:
        print(f"❌ Failed to initialize neural generator: {e}")
        print("🔄 Using procedural generation only...")
        
        test_prompts = [
            "a large red sphere",
            "a small blue cube", 
            "a tall green cylinder",
            "a tiny yellow cone"
        ]
        
        for i, prompt in enumerate(test_prompts):
            print(f"\nPrompt {i+1}: '{prompt}'")
            mesh = create_procedural_fallback(prompt)
            output_path = f"procedural_output_{i+1}.obj"
            mesh.export(output_path)
            print(f"  💾 Saved: {output_path}")


if __name__ == "__main__":
    main()