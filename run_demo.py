#!/usr/bin/env python3
"""
Fast3D Demo Runner

Quick demo script to test the web application with sample data.
"""

import os
import time
import requests
import json
from PIL import Image
import numpy as np

def create_test_image(filename="test_image.jpg", size=(256, 256)):
    """Create a simple test image."""
    # Create a simple geometric shape
    image = np.zeros((*size, 3), dtype=np.uint8)
    
    # Draw a circle
    center = (size[0] // 2, size[1] // 2)
    radius = min(size) // 4
    
    y, x = np.ogrid[:size[0], :size[1]]
    mask = (x - center[0])**2 + (y - center[1])**2 <= radius**2
    
    image[mask] = [100, 150, 255]  # Blue circle
    
    # Save image
    pil_image = Image.fromarray(image)
    pil_image.save(filename)
    print(f"📸 Created test image: {filename}")
    return filename

def test_server_health(base_url="http://localhost:5000"):
    """Test if server is running."""
    try:
        response = requests.get(f"{base_url}/api/health", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Server is healthy: {data['status']}")
            print(f"   Available generators: {data['generators']}")
            return True
        else:
            print(f"❌ Server health check failed: {response.status_code}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"❌ Cannot connect to server: {e}")
        return False

def test_text_generation(base_url="http://localhost:5000"):
    """Test text-to-3D generation."""
    print("\n🔤 Testing Text-to-3D Generation")
    print("-" * 40)
    
    # Test data
    test_prompts = [
        {"text": "a red cube", "method": "basic"},
        {"text": "a blue sphere with smooth surface", "method": "multimodal"},
        {"text": "a futuristic robot", "method": "neural"}
    ]
    
    for i, prompt in enumerate(test_prompts):
        print(f"\n{i+1}. Testing prompt: '{prompt['text']}'")
        
        try:
            # Submit generation request
            response = requests.post(
                f"{base_url}/api/generate/text",
                json=prompt,
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                task_id = data['task_id']
                print(f"   ✅ Task started: {task_id}")
                
                # Poll for completion
                max_wait = 60  # seconds
                start_time = time.time()
                
                while time.time() - start_time < max_wait:
                    status_response = requests.get(f"{base_url}/api/task/{task_id}")
                    if status_response.status_code == 200:
                        status_data = status_response.json()
                        print(f"   📊 Progress: {status_data.get('progress', 0)}% - {status_data.get('message', 'Processing...')}")
                        
                        if status_data['status'] == 'completed':
                            print(f"   🎉 Generation completed!")
                            print(f"   📁 Output: {status_data.get('output_url', 'N/A')}")
                            break
                        elif status_data['status'] == 'error':
                            print(f"   ❌ Generation failed: {status_data.get('message', 'Unknown error')}")
                            break
                    
                    time.sleep(2)
                else:
                    print(f"   ⏰ Timeout waiting for completion")
                    
            else:
                print(f"   ❌ Request failed: {response.status_code}")
                print(f"      {response.text}")
                
        except requests.exceptions.RequestException as e:
            print(f"   ❌ Request error: {e}")

def test_image_generation(base_url="http://localhost:5000"):
    """Test image-to-3D generation."""
    print("\n🖼️ Testing Image-to-3D Generation")
    print("-" * 40)
    
    # Create test image
    test_image_path = create_test_image("demo_test_image.jpg")
    
    try:
        # Submit generation request
        with open(test_image_path, 'rb') as image_file:
            files = {'image': image_file}
            data = {'method': 'depth_estimation'}
            
            response = requests.post(
                f"{base_url}/api/generate/image",
                files=files,
                data=data,
                timeout=10
            )
        
        if response.status_code == 200:
            data = response.json()
            task_id = data['task_id']
            print(f"✅ Image generation task started: {task_id}")
            
            # Poll for completion
            max_wait = 60  # seconds
            start_time = time.time()
            
            while time.time() - start_time < max_wait:
                status_response = requests.get(f"{base_url}/api/task/{task_id}")
                if status_response.status_code == 200:
                    status_data = status_response.json()
                    print(f"📊 Progress: {status_data.get('progress', 0)}% - {status_data.get('message', 'Processing...')}")
                    
                    if status_data['status'] == 'completed':
                        print(f"🎉 Image generation completed!")
                        print(f"📁 Output: {status_data.get('output_url', 'N/A')}")
                        break
                    elif status_data['status'] == 'error':
                        print(f"❌ Generation failed: {status_data.get('message', 'Unknown error')}")
                        break
                
                time.sleep(2)
            else:
                print(f"⏰ Timeout waiting for completion")
                
        else:
            print(f"❌ Request failed: {response.status_code}")
            print(f"   {response.text}")
            
    except requests.exceptions.RequestException as e:
        print(f"❌ Request error: {e}")
    finally:
        # Clean up test image
        if os.path.exists(test_image_path):
            os.remove(test_image_path)

def test_multimodal_generation(base_url="http://localhost:5000"):
    """Test multimodal generation."""
    print("\n🔄 Testing Multimodal Generation")
    print("-" * 40)
    
    # Create test image
    test_image_path = create_test_image("demo_multimodal_image.jpg")
    
    try:
        # Submit generation request
        with open(test_image_path, 'rb') as image_file:
            files = {'image': image_file}
            data = {'text': 'a blue metallic sculpture with smooth curves'}
            
            response = requests.post(
                f"{base_url}/api/generate/multimodal",
                files=files,
                data=data,
                timeout=10
            )
        
        if response.status_code == 200:
            data = response.json()
            task_id = data['task_id']
            print(f"✅ Multimodal generation task started: {task_id}")
            
            # Poll for completion
            max_wait = 60  # seconds
            start_time = time.time()
            
            while time.time() - start_time < max_wait:
                status_response = requests.get(f"{base_url}/api/task/{task_id}")
                if status_response.status_code == 200:
                    status_data = status_response.json()
                    print(f"📊 Progress: {status_data.get('progress', 0)}% - {status_data.get('message', 'Processing...')}")
                    
                    if status_data['status'] == 'completed':
                        print(f"🎉 Multimodal generation completed!")
                        print(f"📁 Output: {status_data.get('output_url', 'N/A')}")
                        break
                    elif status_data['status'] == 'error':
                        print(f"❌ Generation failed: {status_data.get('message', 'Unknown error')}")
                        break
                
                time.sleep(2)
            else:
                print(f"⏰ Timeout waiting for completion")
                
        else:
            print(f"❌ Request failed: {response.status_code}")
            print(f"   {response.text}")
            
    except requests.exceptions.RequestException as e:
        print(f"❌ Request error: {e}")
    finally:
        # Clean up test image
        if os.path.exists(test_image_path):
            os.remove(test_image_path)

def test_gallery(base_url="http://localhost:5000"):
    """Test gallery functionality."""
    print("\n🖼️ Testing Gallery")
    print("-" * 20)
    
    try:
        response = requests.get(f"{base_url}/api/models", timeout=5)
        if response.status_code == 200:
            data = response.json()
            models = data['models']
            print(f"📊 Found {len(models)} generated models")
            
            for i, model in enumerate(models[:3]):  # Show first 3
                print(f"   {i+1}. {model['filename']} ({model['size']} bytes)")
        else:
            print(f"❌ Gallery request failed: {response.status_code}")
            
    except requests.exceptions.RequestException as e:
        print(f"❌ Gallery error: {e}")

def main():
    """Run the demo."""
    print("🚀 Fast3D Web Application Demo")
    print("=" * 50)
    
    base_url = "http://localhost:5000"
    
    # Check server health
    if not test_server_health(base_url):
        print("\n❌ Server is not running. Please start the server first:")
        print("   python app.py")
        print("   or")
        print("   ./start.sh dev")
        return
    
    print(f"\n🌐 Server is running at: {base_url}")
    print(f"🎨 Web interface: {base_url}")
    
    # Run tests
    test_text_generation(base_url)
    test_image_generation(base_url)
    test_multimodal_generation(base_url)
    test_gallery(base_url)
    
    print("\n🎉 Demo completed!")
    print(f"🌐 Visit {base_url} in your browser to try the web interface")

if __name__ == "__main__":
    main()