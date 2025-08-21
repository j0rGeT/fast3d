"""
Image-to-3D Model Generation System

This module implements various approaches for generating 3D models from 2D images,
including depth estimation, photogrammetry, and neural reconstruction methods.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import numpy as np
import cv2
from PIL import Image
import trimesh
import open3d as o3d
from typing import Tuple, List, Optional, Union
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
import mcubes


class DepthEstimator(nn.Module):
    """Neural depth estimation from single images."""
    
    def __init__(self, input_channels: int = 3):
        super().__init__()
        
        # Encoder (downsampling)
        self.encoder = nn.Sequential(
            # Block 1
            nn.Conv2d(input_channels, 64, 7, stride=2, padding=3),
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
            
            # Block 4
            nn.Conv2d(256, 512, 3, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        
        # Decoder (upsampling)
        self.decoder = nn.Sequential(
            # Upsample 1
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # Upsample 2
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # Upsample 3
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Upsample 4
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Final layer
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),
            nn.Sigmoid()  # Normalize depth to [0, 1]
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Estimate depth from RGB image."""
        encoded = self.encoder(x)
        depth = self.decoder(encoded)
        return depth


class PointCloudGenerator:
    """Generate point clouds from RGB-D data."""
    
    def __init__(self, fx: float = 525.0, fy: float = 525.0, cx: float = 320.0, cy: float = 240.0):
        """
        Initialize with camera intrinsic parameters.
        
        Args:
            fx, fy: Focal lengths
            cx, cy: Principal point coordinates
        """
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
    
    def rgbd_to_pointcloud(self, rgb_image: np.ndarray, depth_map: np.ndarray, 
                          max_depth: float = 5.0) -> np.ndarray:
        """
        Convert RGB-D data to point cloud.
        
        Args:
            rgb_image: RGB image (H, W, 3)
            depth_map: Depth map (H, W)
            max_depth: Maximum depth value
        
        Returns:
            Point cloud array (N, 6) with XYZ + RGB
        """
        height, width = depth_map.shape
        
        # Create coordinate grids
        u, v = np.meshgrid(np.arange(width), np.arange(height))
        
        # Convert to 3D coordinates
        z = depth_map * max_depth
        x = (u - self.cx) * z / self.fx
        y = (v - self.cy) * z / self.fy
        
        # Filter valid points (non-zero depth)
        valid_mask = (z > 0) & (z < max_depth)
        
        # Extract valid points
        points_3d = np.stack([x[valid_mask], y[valid_mask], z[valid_mask]], axis=1)
        colors = rgb_image[valid_mask] / 255.0  # Normalize to [0, 1]
        
        # Combine xyz and rgb
        pointcloud = np.concatenate([points_3d, colors], axis=1)
        
        return pointcloud
    
    def filter_pointcloud(self, pointcloud: np.ndarray, voxel_size: float = 0.01) -> np.ndarray:
        """Filter and downsample point cloud."""
        if pointcloud.shape[0] == 0:
            return pointcloud
        
        # Convert to Open3D format
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pointcloud[:, :3])
        pcd.colors = o3d.utility.Vector3dVector(pointcloud[:, 3:6])
        
        # Voxel downsampling
        pcd = pcd.voxel_down_sample(voxel_size)
        
        # Statistical outlier removal
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        
        # Convert back to numpy
        points = np.asarray(pcd.points)
        colors = np.asarray(pcd.colors)
        
        return np.concatenate([points, colors], axis=1)


class StereoDepthEstimator:
    """Stereo vision depth estimation for dual camera setups."""
    
    def __init__(self, baseline: float = 0.1, focal_length: float = 525.0):
        self.baseline = baseline  # Distance between cameras
        self.focal_length = focal_length
        
        # OpenCV stereo matcher
        self.stereo = cv2.StereoBM_create(numDisparities=64, blockSize=15)
    
    def estimate_depth_stereo(self, left_image: np.ndarray, right_image: np.ndarray) -> np.ndarray:
        """Estimate depth from stereo image pair."""
        # Convert to grayscale
        if len(left_image.shape) == 3:
            left_gray = cv2.cvtColor(left_image, cv2.COLOR_RGB2GRAY)
            right_gray = cv2.cvtColor(right_image, cv2.COLOR_RGB2GRAY)
        else:
            left_gray = left_image
            right_gray = right_image
        
        # Compute disparity
        disparity = self.stereo.compute(left_gray, right_gray).astype(np.float32) / 16.0
        
        # Convert disparity to depth
        # Depth = (baseline * focal_length) / disparity
        depth = np.zeros_like(disparity)
        valid_mask = disparity > 0
        depth[valid_mask] = (self.baseline * self.focal_length) / disparity[valid_mask]
        
        # Normalize depth
        depth = np.clip(depth, 0, 10.0)  # Clip to reasonable range
        depth = depth / 10.0  # Normalize to [0, 1]
        
        return depth


class MeshReconstructionEngine:
    """3D mesh reconstruction from point clouds."""
    
    def __init__(self):
        self.alpha = 0.1  # Alpha shape parameter
        self.depth_threshold = 3.0
    
    def pointcloud_to_mesh_poisson(self, pointcloud: np.ndarray) -> trimesh.Trimesh:
        """Reconstruct mesh using Poisson surface reconstruction."""
        if pointcloud.shape[0] < 3:
            return self._create_default_mesh()
        
        try:
            # Convert to Open3D point cloud
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pointcloud[:, :3])
            if pointcloud.shape[1] >= 6:
                pcd.colors = o3d.utility.Vector3dVector(pointcloud[:, 3:6])
            
            # Estimate normals
            pcd.estimate_normals()
            pcd.orient_normals_consistent_tangent_plane(100)
            
            # Poisson reconstruction
            mesh_o3d, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                pcd, depth=8, width=0, scale=1.1, linear_fit=False
            )
            
            # Convert to trimesh
            vertices = np.asarray(mesh_o3d.vertices)
            faces = np.asarray(mesh_o3d.triangles)
            
            if len(vertices) == 0 or len(faces) == 0:
                return self._create_default_mesh()
            
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
            
            # Add colors if available
            if pointcloud.shape[1] >= 6:
                mesh.visual.vertex_colors = self._interpolate_colors(mesh.vertices, pointcloud)
            
            return mesh
            
        except Exception as e:
            print(f"Poisson reconstruction failed: {e}")
            return self._create_default_mesh()
    
    def pointcloud_to_mesh_alpha_shape(self, pointcloud: np.ndarray) -> trimesh.Trimesh:
        """Reconstruct mesh using alpha shapes."""
        if pointcloud.shape[0] < 4:
            return self._create_default_mesh()
        
        try:
            # Use alpha shapes for reconstruction
            from scipy.spatial import Delaunay
            
            points_3d = pointcloud[:, :3]
            
            # Compute Delaunay triangulation
            tri = Delaunay(points_3d)
            
            # Create mesh from triangulation
            mesh = trimesh.Trimesh(vertices=points_3d, faces=tri.simplices)
            
            # Remove degenerate faces
            mesh.remove_degenerate_faces()
            mesh.remove_duplicate_faces()
            
            if pointcloud.shape[1] >= 6:
                mesh.visual.vertex_colors = pointcloud[:, 3:6] * 255
            
            return mesh
            
        except Exception as e:
            print(f"Alpha shape reconstruction failed: {e}")
            return self._create_default_mesh()
    
    def voxel_carving(self, images: List[np.ndarray], camera_poses: List[np.ndarray], 
                     voxel_resolution: int = 64) -> trimesh.Trimesh:
        """3D reconstruction using voxel carving from multiple views."""
        # Initialize voxel grid
        bounds = [-1, 1]  # World coordinate bounds
        voxel_size = (bounds[1] - bounds[0]) / voxel_resolution
        
        # Create voxel grid
        coords = np.linspace(bounds[0], bounds[1], voxel_resolution)
        x, y, z = np.meshgrid(coords, coords, coords, indexing='ij')
        voxel_coords = np.stack([x.flatten(), y.flatten(), z.flatten()], axis=1)
        
        # Initialize all voxels as occupied
        occupancy = np.ones(len(voxel_coords), dtype=bool)
        
        # Carve voxels based on silhouettes from each view
        for image, pose in zip(images, camera_poses):
            # Project voxels to image plane
            projected = self._project_points(voxel_coords, pose)
            
            # Check if voxels are inside silhouette
            silhouette = self._extract_silhouette(image)
            inside_silhouette = self._check_inside_silhouette(projected, silhouette)
            
            # Remove voxels outside silhouette
            occupancy &= inside_silhouette
        
        # Create mesh from occupied voxels
        if np.sum(occupancy) > 0:
            occupied_coords = voxel_coords[occupancy]
            
            # Create voxel grid for marching cubes
            voxel_grid = np.zeros((voxel_resolution, voxel_resolution, voxel_resolution))
            for coord in occupied_coords:
                idx = ((coord - bounds[0]) / voxel_size).astype(int)
                idx = np.clip(idx, 0, voxel_resolution - 1)
                voxel_grid[idx[0], idx[1], idx[2]] = 1.0
            
            # Extract mesh using marching cubes
            vertices, faces = mcubes.marching_cubes(voxel_grid, 0.5)
            vertices = vertices * voxel_size + bounds[0]
            
            return trimesh.Trimesh(vertices=vertices, faces=faces)
        else:
            return self._create_default_mesh()
    
    def _create_default_mesh(self) -> trimesh.Trimesh:
        """Create a default mesh when reconstruction fails."""
        return trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    
    def _interpolate_colors(self, vertices: np.ndarray, pointcloud: np.ndarray) -> np.ndarray:
        """Interpolate colors for mesh vertices from point cloud."""
        from scipy.spatial.distance import cdist
        
        # Find nearest neighbors for each vertex
        distances = cdist(vertices, pointcloud[:, :3])
        nearest_indices = np.argmin(distances, axis=1)
        
        # Get colors from nearest points
        colors = pointcloud[nearest_indices, 3:6] * 255
        
        # Add alpha channel
        colors_rgba = np.column_stack([colors, np.full(len(colors), 255)])
        
        return colors_rgba.astype(np.uint8)
    
    def _project_points(self, points_3d: np.ndarray, camera_pose: np.ndarray) -> np.ndarray:
        """Project 3D points to 2D image coordinates."""
        # Simple perspective projection
        # This is a simplified version - real implementation would use full camera matrix
        focal_length = 525.0
        
        # Transform points to camera coordinate system
        points_cam = points_3d @ camera_pose[:3, :3].T + camera_pose[:3, 3]
        
        # Project to image plane
        projected = np.zeros((len(points_3d), 2))
        valid_mask = points_cam[:, 2] > 0  # Points in front of camera
        
        projected[valid_mask, 0] = (points_cam[valid_mask, 0] * focal_length / points_cam[valid_mask, 2]) + 320
        projected[valid_mask, 1] = (points_cam[valid_mask, 1] * focal_length / points_cam[valid_mask, 2]) + 240
        
        return projected
    
    def _extract_silhouette(self, image: np.ndarray) -> np.ndarray:
        """Extract silhouette mask from image."""
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Threshold to create binary mask
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        
        return binary
    
    def _check_inside_silhouette(self, projected_points: np.ndarray, silhouette: np.ndarray) -> np.ndarray:
        """Check which projected points are inside the silhouette."""
        height, width = silhouette.shape
        inside = np.zeros(len(projected_points), dtype=bool)
        
        for i, point in enumerate(projected_points):
            x, y = int(point[0]), int(point[1])
            if 0 <= x < width and 0 <= y < height:
                inside[i] = silhouette[y, x] > 0
        
        return inside


class ImageTo3DConverter:
    """Main class for converting images to 3D models."""
    
    def __init__(self, device: str = "cpu"):
        self.device = device
        
        # Initialize components
        self.depth_estimator = DepthEstimator().to(device)
        self.pointcloud_generator = PointCloudGenerator()
        self.stereo_estimator = StereoDepthEstimator()
        self.mesh_reconstructor = MeshReconstructionEngine()
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def single_image_to_3d(self, image_path: str, method: str = "depth_estimation") -> trimesh.Trimesh:
        """
        Convert single image to 3D model.
        
        Args:
            image_path: Path to input image
            method: Method to use ('depth_estimation', 'shape_from_shading')
        
        Returns:
            Generated 3D mesh
        """
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_np = np.array(image)
        
        if method == "depth_estimation":
            return self._depth_estimation_method(image, image_np)
        elif method == "shape_from_shading":
            return self._shape_from_shading_method(image_np)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def stereo_images_to_3d(self, left_image_path: str, right_image_path: str) -> trimesh.Trimesh:
        """Convert stereo image pair to 3D model."""
        # Load images
        left_image = np.array(Image.open(left_image_path).convert('RGB'))
        right_image = np.array(Image.open(right_image_path).convert('RGB'))
        
        # Estimate depth using stereo
        depth_map = self.stereo_estimator.estimate_depth_stereo(left_image, right_image)
        
        # Generate point cloud
        pointcloud = self.pointcloud_generator.rgbd_to_pointcloud(left_image, depth_map)
        
        # Filter point cloud
        pointcloud = self.pointcloud_generator.filter_pointcloud(pointcloud)
        
        # Reconstruct mesh
        mesh = self.mesh_reconstructor.pointcloud_to_mesh_poisson(pointcloud)
        
        return mesh
    
    def multi_view_to_3d(self, image_paths: List[str], camera_poses: Optional[List[np.ndarray]] = None) -> trimesh.Trimesh:
        """Convert multiple views to 3D model using photogrammetry."""
        images = []
        for path in image_paths:
            image = np.array(Image.open(path).convert('RGB'))
            images.append(image)
        
        # Generate default camera poses if not provided
        if camera_poses is None:
            camera_poses = self._generate_default_camera_poses(len(images))
        
        # Use voxel carving
        mesh = self.mesh_reconstructor.voxel_carving(images, camera_poses)
        
        return mesh
    
    def _depth_estimation_method(self, image_pil: Image.Image, image_np: np.ndarray) -> trimesh.Trimesh:
        """Generate 3D model using depth estimation."""
        try:
            # Preprocess for neural network
            image_tensor = self.transform(image_pil).unsqueeze(0).to(self.device)
            
            # Estimate depth
            with torch.no_grad():
                depth_map = self.depth_estimator(image_tensor)
                depth_map = depth_map.squeeze().cpu().numpy()
            
            # Resize depth map to match original image
            h, w = image_np.shape[:2]
            depth_map = cv2.resize(depth_map, (w, h))
            
            # Generate point cloud
            pointcloud = self.pointcloud_generator.rgbd_to_pointcloud(image_np, depth_map)
            
            # Filter point cloud
            pointcloud = self.pointcloud_generator.filter_pointcloud(pointcloud)
            
            # Reconstruct mesh
            mesh = self.mesh_reconstructor.pointcloud_to_mesh_poisson(pointcloud)
            
            return mesh
            
        except Exception as e:
            print(f"Depth estimation failed: {e}")
            return self._create_fallback_mesh(image_np)
    
    def _shape_from_shading_method(self, image: np.ndarray) -> trimesh.Trimesh:
        """Generate 3D model using shape from shading."""
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Normalize
        gray = gray.astype(np.float32) / 255.0
        
        # Simple height map from intensity
        height_map = gray
        
        # Apply Gaussian blur for smoother surface
        height_map = cv2.GaussianBlur(height_map, (5, 5), 1.0)
        
        # Generate 3D coordinates
        h, w = height_map.shape
        x = np.linspace(-1, 1, w)
        y = np.linspace(-1, 1, h)
        X, Y = np.meshgrid(x, y)
        
        # Create vertices
        vertices = []
        colors = []
        for i in range(h):
            for j in range(w):
                vertices.append([X[i, j], Y[i, j], height_map[i, j] * 0.5])
                if len(image.shape) == 3:
                    colors.append(image[i, j] / 255.0)
                else:
                    colors.append([gray[i, j], gray[i, j], gray[i, j]])
        
        vertices = np.array(vertices)
        colors = np.array(colors)
        
        # Create faces (triangulate grid)
        faces = []
        for i in range(h - 1):
            for j in range(w - 1):
                # Two triangles per quad
                v1 = i * w + j
                v2 = i * w + (j + 1)
                v3 = (i + 1) * w + j
                v4 = (i + 1) * w + (j + 1)
                
                faces.append([v1, v2, v3])
                faces.append([v2, v4, v3])
        
        faces = np.array(faces)
        
        # Create mesh
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        mesh.visual.vertex_colors = np.column_stack([colors * 255, np.full(len(colors), 255)])
        
        return mesh
    
    def _create_fallback_mesh(self, image: np.ndarray) -> trimesh.Mesh:
        """Create fallback mesh when neural methods fail."""
        # Use shape from shading as fallback
        return self._shape_from_shading_method(image)
    
    def _generate_default_camera_poses(self, num_views: int) -> List[np.ndarray]:
        """Generate default camera poses in a circle around the object."""
        poses = []
        radius = 3.0
        
        for i in range(num_views):
            angle = 2 * np.pi * i / num_views
            
            # Camera position
            cam_pos = np.array([radius * np.cos(angle), 0, radius * np.sin(angle)])
            
            # Look at origin
            forward = -cam_pos / np.linalg.norm(cam_pos)
            up = np.array([0, 1, 0])
            right = np.cross(forward, up)
            up = np.cross(right, forward)
            
            # Create pose matrix
            pose = np.eye(4)
            pose[:3, 0] = right
            pose[:3, 1] = up
            pose[:3, 2] = forward
            pose[:3, 3] = cam_pos
            
            poses.append(pose)
        
        return poses
    
    def visualize_depth(self, image_path: str, save_path: str = None):
        """Visualize estimated depth map."""
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            depth_map = self.depth_estimator(image_tensor)
            depth_map = depth_map.squeeze().cpu().numpy()
        
        # Plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        ax1.imshow(image)
        ax1.set_title('Original Image')
        ax1.axis('off')
        
        im = ax2.imshow(depth_map, cmap='viridis')
        ax2.set_title('Estimated Depth')
        ax2.axis('off')
        plt.colorbar(im, ax=ax2)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()


def main():
    """Demonstration of image-to-3D conversion."""
    print("Image-to-3D Conversion Demo")
    print("=" * 40)
    
    # Initialize converter
    device = "cuda" if torch.cuda.is_available() else "cpu"
    converter = ImageTo3DConverter(device=device)
    
    # Test with a sample image (create a simple test image if none provided)
    test_image_path = "test_image.jpg"
    
    # Create a simple test image
    test_image = np.zeros((256, 256, 3), dtype=np.uint8)
    cv2.circle(test_image, (128, 128), 80, (255, 255, 255), -1)
    cv2.imwrite(test_image_path, test_image)
    
    print(f"Created test image: {test_image_path}")
    
    # Test different methods
    methods = ["depth_estimation", "shape_from_shading"]
    
    for method in methods:
        print(f"\nTesting method: {method}")
        try:
            mesh = converter.single_image_to_3d(test_image_path, method=method)
            output_path = f"image_to_3d_{method}.obj"
            mesh.export(output_path)
            print(f"✅ Generated: {output_path}")
            print(f"   Vertices: {len(mesh.vertices)}, Faces: {len(mesh.faces)}")
        except Exception as e:
            print(f"❌ Failed: {e}")
    
    # Visualize depth estimation
    try:
        converter.visualize_depth(test_image_path, "depth_visualization.png")
        print("📊 Depth visualization saved: depth_visualization.png")
    except Exception as e:
        print(f"⚠️ Depth visualization failed: {e}")


if __name__ == "__main__":
    main()