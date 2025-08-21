#!/usr/bin/env python3
"""
Demo script for Fast3D Multimodal Text/Image-to-3D Generation System

This script demonstrates the capabilities of the text-to-3D, image-to-3D,
and multimodal generation system with various examples and interactive mode.
"""

import os
import sys
import argparse
import cv2
import numpy as np
from PIL import Image
from text_to_3d import TextTo3DGenerator
from advanced_generator import AdvancedTextTo3D
from neural_text_to_3d import NeuralTextTo3D, create_procedural_fallback
from image_to_3d import ImageTo3DConverter
from multimodal_3d_generator import MultiModal3DGenerator, GenerationConfig


def run_basic_demo():
    """Run basic text-to-3D demo with predefined examples."""
    print("🚀 Fast3D Basic Demo")
    print("=" * 50)
    
    generator = TextTo3DGenerator()
    
    # Create output directory
    os.makedirs("demo_output", exist_ok=True)
    
    examples = [
        ("Basic Shapes", [
            "a red cube",
            "a blue sphere", 
            "a green cylinder",
            "a yellow cone"
        ]),
        ("Size Variations", [
            "a tiny metallic sphere",
            "a huge wooden box",
            "a thin tall tower",
            "a wide flat surface"
        ]),
        ("Surface Properties", [
            "a smooth glass ball",
            "a rough stone cube",
            "a bumpy textured sphere",
            "a shiny metallic cylinder"
        ]),
        ("Complex Objects", [
            "a twisted spiral cone",
            "a complex detailed sphere with noise",
            "a bent curved cylinder",
            "a faceted crystal formation"
        ])
    ]
    
    model_count = 0
    
    for category, prompts in examples:
        print(f"\n📁 {category}")
        print("-" * 30)
        
        for prompt in prompts:
            model_count += 1
            output_file = f"demo_output/model_{model_count:02d}_{prompt.replace(' ', '_').replace(',', '')}.obj"
            
            print(f"  Generating: '{prompt}'")
            
            try:
                mesh = generator.generate(prompt, output_file, format='obj')
                info = generator.get_model_info(mesh)
                
                print(f"    ✅ Success: {info['vertices']} vertices, {info['faces']} faces")
                
            except Exception as e:
                print(f"    ❌ Error: {str(e)}")
    
    print(f"\n🎉 Demo completed! Generated {model_count} models in 'demo_output/' directory")


def run_advanced_demo():
    """Run advanced text-to-3D demo with semantic understanding."""
    print("🚀 Fast3D Advanced Demo")
    print("=" * 50)
    
    generator = AdvancedTextTo3D()
    
    # Create output directory
    os.makedirs("advanced_output", exist_ok=True)
    
    advanced_examples = [
        ("Architectural Objects", [
            "a modern glass skyscraper with clean lines",
            "an ancient stone castle with weathered walls",
            "a futuristic metallic building with curved surfaces",
            "a traditional wooden house with rough textures"
        ]),
        ("Vehicles and Machines", [
            "a sleek metallic sports car",
            "an old rusty truck with worn surfaces",
            "a futuristic spaceship with smooth hull",
            "a vintage airplane with metallic finish"
        ]),
        ("Natural Objects", [
            "a jagged mountain peak with rocky surface",
            "a smooth river stone with polished finish",
            "a twisted tree trunk with bark texture",
            "a crystal cave formation with faceted surfaces"
        ]),
        ("Artistic Objects", [
            "an ornate baroque sculpture with elaborate details",
            "a minimalist modern art piece with clean geometry",
            "a decorative vase with intricate patterns",
            "an abstract twisted form with flowing curves"
        ])
    ]
    
    model_count = 0
    
    for category, prompts in advanced_examples:
        print(f"\n📁 {category}")
        print("-" * 40)
        
        for prompt in prompts:
            model_count += 1
            output_file = f"advanced_output/advanced_{model_count:02d}.obj"
            
            print(f"  Analyzing: '{prompt}'")
            
            try:
                # Analyze the prompt first
                features = generator.analyze_prompt(prompt)
                
                print("    🔍 Extracted features:")
                key_features = ['primitive', 'complexity', 'roughness', 'metallic', 'transparency']
                for key in key_features:
                    if key in features:
                        value = features[key]
                        if isinstance(value, float):
                            print(f"      {key}: {value:.2f}")
                        else:
                            print(f"      {key}: {value}")
                
                # Generate the model
                mesh, full_features = generator.generate_advanced(prompt, output_file)
                
                print(f"    ✅ Generated: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
                
            except Exception as e:
                print(f"    ❌ Error: {str(e)}")
    
    print(f"\n🎉 Advanced demo completed! Generated {model_count} models in 'advanced_output/' directory")


def run_interactive_mode():
    """Run interactive mode for custom text prompts."""
    print("🚀 Fast3D Interactive Mode")
    print("=" * 50)
    print("Enter text descriptions to generate 3D models.")
    print("Type 'quit' to exit, 'help' for commands.")
    print()
    
    generator = TextTo3DGenerator()
    advanced_generator = AdvancedTextTo3D()
    
    # Create output directory
    os.makedirs("interactive_output", exist_ok=True)
    
    model_count = 0
    
    while True:
        try:
            prompt = input("🎯 Enter description: ").strip()
            
            if prompt.lower() in ['quit', 'exit', 'q']:
                break
            elif prompt.lower() == 'help':
                print_help()
                continue
            elif prompt == '':
                continue
            
            # Ask for generation mode
            mode = input("Choose mode (b)asic or (a)dvanced [b]: ").strip().lower()
            if mode == '':
                mode = 'b'
            
            model_count += 1
            
            if mode in ['a', 'advanced']:
                # Advanced mode
                output_file = f"interactive_output/interactive_adv_{model_count:02d}.obj"
                print(f"🔍 Analyzing with advanced generator...")
                
                features = advanced_generator.analyze_prompt(prompt)
                print("📊 Key features:")
                for key, value in list(features.items())[:5]:
                    if isinstance(value, float):
                        print(f"  {key}: {value:.2f}")
                    else:
                        print(f"  {key}: {value}")
                
                mesh, _ = advanced_generator.generate_advanced(prompt, output_file)
            else:
                # Basic mode
                output_file = f"interactive_output/interactive_{model_count:02d}.obj"
                print(f"⚙️  Generating with basic generator...")
                
                mesh = generator.generate(prompt, output_file, format='obj')
            
            # Show results
            info = generator.get_model_info(mesh) if mode != 'a' else {
                'vertices': len(mesh.vertices),
                'faces': len(mesh.faces),
                'volume': mesh.volume if hasattr(mesh, 'volume') else 0,
                'surface_area': mesh.area if hasattr(mesh, 'area') else 0
            }
            
            print(f"✅ Generated: {output_file}")
            print(f"📈 Stats: {info['vertices']} vertices, {info['faces']} faces")
            if 'volume' in info:
                print(f"📐 Volume: {info['volume']:.3f}, Surface area: {info['surface_area']:.3f}")
            print()
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            print()
    
    print(f"🎉 Interactive session completed! Generated {model_count} models.")


def print_help():
    """Print help information for interactive mode."""
    print("""
📚 Fast3D Help
--------------

Text Description Guidelines:
• Use simple, descriptive language
• Specify shape, size, color, and material
• Examples:
  - "a large blue sphere"
  - "a twisted metallic tower"
  - "a rough stone cube with bumpy surface"

Supported Features:
• Shapes: cube, sphere, cylinder, cone, torus, etc.
• Sizes: tiny, small, large, huge, tall, thin, etc.
• Colors: red, blue, green, yellow, etc.
• Materials: metal, wood, stone, glass, plastic, etc.
• Textures: smooth, rough, bumpy, shiny, matte, etc.
• Effects: twisted, curved, faceted, etc.

Generation Modes:
• Basic: Fast generation with standard features
• Advanced: Slower but with semantic understanding

Commands:
• help - Show this help
• quit - Exit interactive mode
""")


def run_neural_demo():
    """Run neural text-to-3D demo."""
    print("🚀 Fast3D Neural Demo")
    print("=" * 50)
    
    try:
        generator = NeuralTextTo3D()
        os.makedirs("neural_output", exist_ok=True)
        
        neural_prompts = [
            "a futuristic spacecraft with sleek design",
            "an ancient temple with stone columns",
            "a mechanical robot with articulated joints",
            "a fantasy crystal with magical glow"
        ]
        
        for i, prompt in enumerate(neural_prompts):
            print(f"\nPrompt {i+1}: '{prompt}'")
            try:
                mesh = generator.generate_from_text(prompt)
                output_file = f"neural_output/neural_{i+1}.obj"
                mesh.export(output_file)
                print(f"✅ Generated: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
            except Exception as e:
                print(f"❌ Neural generation failed: {e}")
                mesh = create_procedural_fallback(prompt)
                output_file = f"neural_output/fallback_{i+1}.obj"
                mesh.export(output_file)
                print(f"🔄 Fallback generated: {len(mesh.vertices)} vertices")
                
    except Exception as e:
        print(f"❌ Neural demo failed: {e}")


def run_image_demo():
    """Run image-to-3D demo."""
    print("🚀 Fast3D Image-to-3D Demo")
    print("=" * 50)
    
    try:
        generator = ImageTo3DConverter()
        os.makedirs("image_output", exist_ok=True)
        
        # Create sample test images
        test_images = []
        
        # Create a simple circle image
        circle_img = np.zeros((256, 256, 3), dtype=np.uint8)
        cv2.circle(circle_img, (128, 128), 80, (255, 255, 255), -1)
        circle_path = "image_output/test_circle.jpg"
        cv2.imwrite(circle_path, circle_img)
        test_images.append(("circle", circle_path))
        
        # Create a square image
        square_img = np.zeros((256, 256, 3), dtype=np.uint8)
        cv2.rectangle(square_img, (64, 64), (192, 192), (255, 255, 255), -1)
        square_path = "image_output/test_square.jpg"
        cv2.imwrite(square_path, square_img)
        test_images.append(("square", square_path))
        
        # Create a gradient image
        gradient_img = np.zeros((256, 256, 3), dtype=np.uint8)
        for y in range(256):
            gradient_img[y, :, :] = int(y)
        gradient_path = "image_output/test_gradient.jpg"
        cv2.imwrite(gradient_path, gradient_img)
        test_images.append(("gradient", gradient_path))
        
        print(f"Created {len(test_images)} test images")
        
        methods = ["depth_estimation", "shape_from_shading"]
        
        for method in methods:
            print(f"\n📸 Testing method: {method}")
            for name, image_path in test_images:
                try:
                    mesh = generator.single_image_to_3d(image_path, method=method)
                    output_file = f"image_output/{name}_{method}.obj"
                    mesh.export(output_file)
                    print(f"  ✅ {name}: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
                except Exception as e:
                    print(f"  ❌ {name} failed: {e}")
                    
    except Exception as e:
        print(f"❌ Image demo failed: {e}")


def run_multimodal_demo():
    """Run multimodal text+image-to-3D demo."""
    print("🚀 Fast3D Multimodal Demo")
    print("=" * 50)
    
    try:
        config = GenerationConfig()
        config.mesh_quality = "medium"
        generator = MultiModal3DGenerator(config)
        
        os.makedirs("multimodal_output", exist_ok=True)
        
        # Create a test image
        test_img = np.zeros((256, 256, 3), dtype=np.uint8)
        cv2.circle(test_img, (128, 128), 100, (100, 150, 255), -1)  # Blue circle
        test_image_path = "multimodal_output/test_multimodal.jpg"
        cv2.imwrite(test_image_path, test_img)
        
        multimodal_examples = [
            ("a blue metallic sphere with smooth surface", test_image_path),
            ("a futuristic object with curves", test_image_path),
            ("a decorative sculpture", test_image_path)
        ]
        
        print(f"Testing multimodal generation:")
        
        for i, (text, image_path) in enumerate(multimodal_examples):
            print(f"\nExample {i+1}:")
            print(f"  Text: '{text}'")
            print(f"  Image: {image_path}")
            
            try:
                mesh, metadata = generator.generate_from_multimodal(
                    text, 
                    image_path, 
                    output_path=f"multimodal_output/multimodal_{i+1}.obj"
                )
                print(f"  ✅ Generated: {metadata['vertices']} vertices, {metadata['faces']} faces")
                print(f"     Method: {metadata['generator']}")
            except Exception as e:
                print(f"  ❌ Failed: {e}")
                
    except Exception as e:
        print(f"❌ Multimodal demo failed: {e}")


def run_comprehensive_interactive():
    """Run comprehensive interactive mode with all features."""
    print("🚀 Fast3D Comprehensive Interactive Mode")
    print("=" * 60)
    print("Generate 3D models from text, images, or both!")
    print("Commands: text, image, multimodal, help, quit")
    print()
    
    # Initialize generators
    generators = {}
    
    try:
        generators['basic'] = TextTo3DGenerator()
        print("✅ Basic text generator ready")
    except Exception as e:
        print(f"⚠️ Basic generator failed: {e}")
    
    try:
        generators['advanced'] = AdvancedTextTo3D()
        print("✅ Advanced text generator ready")
    except Exception as e:
        print(f"⚠️ Advanced generator failed: {e}")
    
    try:
        generators['neural'] = NeuralTextTo3D()
        print("✅ Neural text generator ready")
    except Exception as e:
        print(f"⚠️ Neural generator failed: {e}")
    
    try:
        generators['image'] = ImageTo3DConverter()
        print("✅ Image generator ready")
    except Exception as e:
        print(f"⚠️ Image generator failed: {e}")
    
    try:
        config = GenerationConfig()
        generators['multimodal'] = MultiModal3DGenerator(config)
        print("✅ Multimodal generator ready")
    except Exception as e:
        print(f"⚠️ Multimodal generator failed: {e}")
    
    os.makedirs("interactive_comprehensive", exist_ok=True)
    model_count = 0
    
    while True:
        try:
            command = input("\n🎮 Command (text/image/multimodal/help/quit): ").strip().lower()
            
            if command in ['quit', 'exit', 'q']:
                break
            elif command == 'help':
                print_comprehensive_help()
                continue
            elif command == 'text':
                model_count = handle_text_generation(generators, model_count)
            elif command == 'image':
                model_count = handle_image_generation(generators, model_count)
            elif command == 'multimodal':
                model_count = handle_multimodal_generation(generators, model_count)
            else:
                print("❓ Unknown command. Type 'help' for available commands.")
                
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
    
    print(f"🎉 Generated {model_count} models total!")


def handle_text_generation(generators, model_count):
    """Handle text-to-3D generation."""
    prompt = input("📝 Enter text description: ").strip()
    if not prompt:
        return model_count
    
    # Ask for method
    method = input("Choose method (b)asic/(a)dvanced/(n)eural [b]: ").strip().lower()
    if method == '':
        method = 'b'
    
    model_count += 1
    output_file = f"interactive_comprehensive/text_{model_count:03d}.obj"
    
    try:
        if method in ['a', 'advanced'] and 'advanced' in generators:
            mesh, features = generators['advanced'].generate_advanced(prompt, output_file)
            print(f"✅ Advanced generation: {len(mesh.vertices)} vertices")
        elif method in ['n', 'neural'] and 'neural' in generators:
            mesh = generators['neural'].generate_from_text(prompt)
            mesh.export(output_file)
            print(f"✅ Neural generation: {len(mesh.vertices)} vertices")
        elif 'basic' in generators:
            mesh = generators['basic'].generate(prompt, output_file, format='obj')
            print(f"✅ Basic generation: {len(mesh.vertices)} vertices")
        else:
            mesh = create_procedural_fallback(prompt)
            mesh.export(output_file)
            print(f"🔄 Fallback generation: {len(mesh.vertices)} vertices")
            
        print(f"💾 Saved: {output_file}")
        
    except Exception as e:
        print(f"❌ Generation failed: {e}")
    
    return model_count


def handle_image_generation(generators, model_count):
    """Handle image-to-3D generation."""
    image_path = input("🖼️ Enter image path: ").strip()
    if not image_path or not os.path.exists(image_path):
        print("❌ Image file not found")
        return model_count
    
    method = input("Choose method (d)epth/(s)hading [d]: ").strip().lower()
    if method == '':
        method = 'd'
    
    method_name = "depth_estimation" if method in ['d', 'depth'] else "shape_from_shading"
    
    model_count += 1
    output_file = f"interactive_comprehensive/image_{model_count:03d}.obj"
    
    try:
        if 'image' in generators:
            mesh = generators['image'].single_image_to_3d(image_path, method=method_name)
            mesh.export(output_file)
            print(f"✅ Image generation: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
        else:
            print("❌ Image generator not available")
            return model_count
            
        print(f"💾 Saved: {output_file}")
        
    except Exception as e:
        print(f"❌ Generation failed: {e}")
    
    return model_count


def handle_multimodal_generation(generators, model_count):
    """Handle multimodal text+image generation."""
    prompt = input("📝 Enter text description: ").strip()
    if not prompt:
        return model_count
    
    image_path = input("🖼️ Enter image path: ").strip()
    if not image_path or not os.path.exists(image_path):
        print("❌ Image file not found")
        return model_count
    
    model_count += 1
    output_file = f"interactive_comprehensive/multimodal_{model_count:03d}.obj"
    
    try:
        if 'multimodal' in generators:
            mesh, metadata = generators['multimodal'].generate_from_multimodal(
                prompt, image_path, output_file
            )
            print(f"✅ Multimodal generation: {metadata['vertices']} vertices, {metadata['faces']} faces")
            print(f"   Method: {metadata['generator']}")
        else:
            print("❌ Multimodal generator not available")
            return model_count
            
        print(f"💾 Saved: {output_file}")
        
    except Exception as e:
        print(f"❌ Generation failed: {e}")
    
    return model_count


def print_comprehensive_help():
    """Print comprehensive help information."""
    print("""
📚 Fast3D Comprehensive Help
============================

🎮 Commands:
• text - Generate 3D model from text description
• image - Generate 3D model from image file
• multimodal - Generate from both text and image
• help - Show this help
• quit - Exit interactive mode

📝 Text Generation:
• Basic: Fast rule-based generation
• Advanced: Semantic understanding with materials
• Neural: Deep learning-based generation (experimental)

🖼️ Image Generation:
• Depth estimation: Use neural depth estimation
• Shape from shading: Use photometric stereo approach

🔀 Multimodal Generation:
• Combines text and image information
• Uses attention-based feature fusion
• Provides best quality results

💡 Tips:
• Use descriptive text: "a large blue metallic sphere"
• Images work best with clear objects and good lighting
• Multimodal gives the most detailed results
• Generated models are saved in 'interactive_comprehensive/' directory

📁 Output Formats:
• OBJ files with materials and colors
• Can be opened in Blender, MeshLab, or other 3D software
""")


def main():
    """Main entry point for the demo script."""
    parser = argparse.ArgumentParser(description="Fast3D Multimodal Demo")
    parser.add_argument(
        'mode', 
        nargs='?', 
        choices=['basic', 'advanced', 'neural', 'image', 'multimodal', 'interactive', 'comprehensive', 'all'],
        default='comprehensive',
        help='Demo mode to run (default: comprehensive)'
    )
    parser.add_argument(
        '--prompt', 
        type=str,
        help='Single text prompt to generate (for quick testing)'
    )
    parser.add_argument(
        '--image',
        type=str,
        help='Image path for image-to-3D generation'
    )
    
    args = parser.parse_args()
    
    # Quick generation modes
    if args.prompt:
        print(f"🎯 Quick text generation: '{args.prompt}'")
        try:
            generator = MultiModal3DGenerator()
            mesh, metadata = generator.generate_from_text(args.prompt, "quick_text_output.obj")
            print(f"✅ Generated: {metadata['vertices']} vertices, {metadata['faces']} faces")
        except Exception as e:
            print(f"❌ Failed: {e}")
        return
    
    if args.image:
        print(f"🖼️ Quick image generation: {args.image}")
        try:
            generator = MultiModal3DGenerator()
            mesh, metadata = generator.generate_from_image(args.image, "quick_image_output.obj")
            print(f"✅ Generated: {metadata['vertices']} vertices, {metadata['faces']} faces")
        except Exception as e:
            print(f"❌ Failed: {e}")
        return
    
    # Run demo modes
    if args.mode == 'basic':
        run_basic_demo()
    elif args.mode == 'advanced':
        run_advanced_demo()
    elif args.mode == 'neural':
        run_neural_demo()
    elif args.mode == 'image':
        run_image_demo()
    elif args.mode == 'multimodal':
        run_multimodal_demo()
    elif args.mode == 'interactive':
        run_interactive_mode()
    elif args.mode == 'comprehensive':
        run_comprehensive_interactive()
    elif args.mode == 'all':
        print("🎬 Running all demos...")
        run_basic_demo()
        print("\n" + "="*60 + "\n")
        run_advanced_demo()
        print("\n" + "="*60 + "\n")
        run_neural_demo()
        print("\n" + "="*60 + "\n")
        run_image_demo()
        print("\n" + "="*60 + "\n")
        run_multimodal_demo()


if __name__ == "__main__":
    main()