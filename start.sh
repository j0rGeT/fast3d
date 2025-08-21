#!/bin/bash

# Fast3D Application Startup Script

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}🚀 Starting Fast3D Application${NC}"
echo "================================="

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}❌ Python 3 is not installed${NC}"
    exit 1
fi

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo -e "${YELLOW}📦 Creating virtual environment...${NC}"
    python3 -m venv venv
fi

# Activate virtual environment
echo -e "${BLUE}🔧 Activating virtual environment...${NC}"
source venv/bin/activate

# Install dependencies
echo -e "${BLUE}📥 Installing dependencies...${NC}"
pip install -r requirements.txt

# Create necessary directories
echo -e "${BLUE}📁 Creating directories...${NC}"
mkdir -p uploads outputs static templates logs

# Check for environment file
if [ ! -f ".env" ]; then
    echo -e "${YELLOW}⚠️  .env file not found, copying from example...${NC}"
    cp .env.example .env
    echo -e "${YELLOW}📝 Please edit .env file with your configuration${NC}"
fi

# Load environment variables
if [ -f ".env" ]; then
    export $(cat .env | grep -v '^#' | xargs)
fi

# Check GPU availability
echo -e "${BLUE}🔍 Checking system capabilities...${NC}"
python3 -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA device: {torch.cuda.get_device_name(0)}')
    print(f'CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
else:
    print('Running on CPU')
"

# Function to start development server
start_dev() {
    echo -e "${GREEN}🔧 Starting development server...${NC}"
    python3 app.py --debug
}

# Function to start production server
start_prod() {
    echo -e "${GREEN}🚀 Starting production server...${NC}"
    gunicorn --worker-class eventlet --workers 1 --bind 0.0.0.0:${PORT:-5000} --timeout 300 app:server.app
}

# Function to start with Docker
start_docker() {
    echo -e "${BLUE}🐳 Starting with Docker...${NC}"
    if ! command -v docker &> /dev/null; then
        echo -e "${RED}❌ Docker is not installed${NC}"
        exit 1
    fi
    
    if ! command -v docker-compose &> /dev/null; then
        echo -e "${RED}❌ Docker Compose is not installed${NC}"
        exit 1
    fi
    
    docker-compose up --build
}

# Function to run tests
run_tests() {
    echo -e "${BLUE}🧪 Running tests...${NC}"
    python3 -m pytest tests/ -v
}

# Function to check health
health_check() {
    echo -e "${BLUE}🏥 Checking application health...${NC}"
    curl -f http://localhost:${PORT:-5000}/api/health || {
        echo -e "${RED}❌ Health check failed${NC}"
        exit 1
    }
    echo -e "${GREEN}✅ Application is healthy${NC}"
}

# Parse command line arguments
case "${1:-dev}" in
    "dev"|"development")
        start_dev
        ;;
    "prod"|"production")
        start_prod
        ;;
    "docker")
        start_docker
        ;;
    "test"|"tests")
        run_tests
        ;;
    "health")
        health_check
        ;;
    "help"|"--help"|"-h")
        echo "Usage: $0 [dev|prod|docker|test|health]"
        echo ""
        echo "Commands:"
        echo "  dev        Start development server (default)"
        echo "  prod       Start production server"
        echo "  docker     Start with Docker Compose"
        echo "  test       Run tests"
        echo "  health     Check application health"
        echo "  help       Show this help message"
        ;;
    *)
        echo -e "${RED}❌ Unknown command: $1${NC}"
        echo "Use '$0 help' for usage information"
        exit 1
        ;;
esac