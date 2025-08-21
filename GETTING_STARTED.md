# Getting Started with Fast3D

快速开始使用Fast3D多模态3D模型生成系统。

## 🚀 快速启动

### 1. 环境准备

```bash
# 克隆项目
git clone <repository-url>
cd fast3d

# 创建虚拟环境
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate     # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 启动Web应用

```bash
# 使用启动脚本（推荐）
./start.sh dev

# 或直接运行
python app.py

# 浏览器访问
http://localhost:5000
```

### 3. 测试功能

```bash
# 运行API测试
python run_demo.py

# 命令行模式
python demo.py comprehensive
```

## 🎯 主要功能

### 1. 文本转3D模型
- 输入自然语言描述
- 支持多种生成算法
- 实时进度显示
- 在线3D预览

### 2. 图片转3D模型  
- 上传单张图片
- 深度估计重建
- 立体视觉支持
- 点云处理

### 3. 多模态生成
- 文本+图片结合
- 注意力机制融合
- 增强质量输出
- 语义理解优化

### 4. 实时可视化
- Three.js 3D查看器
- 交互式控制
- 模型信息展示
- 文件下载

## 🔧 配置选项

### 环境变量 (.env)
```bash
# 服务器配置
HOST=0.0.0.0
PORT=5000
SECRET_KEY=your-secret-key

# 生成配置
DEFAULT_RESOLUTION=64
DEFAULT_MESH_QUALITY=medium
DEVICE=auto  # auto, cpu, cuda

# 文件配置
MAX_CONTENT_LENGTH=16777216  # 16MB
UPLOAD_FOLDER=uploads
OUTPUT_FOLDER=outputs
```

### 生成方法选择
- **Basic**: 快速规则生成
- **Neural**: 神经网络生成  
- **Multimodal**: 最佳质量（推荐）

## 📁 项目结构

```
fast3d/
├── app.py                      # Flask Web服务器
├── multimodal_3d_generator.py  # 多模态生成器
├── neural_text_to_3d.py        # 神经网络文本生成
├── image_to_3d.py              # 图片转3D
├── templates/
│   └── index.html              # 前端页面
├── static/
│   └── app.js                  # 前端JavaScript
├── uploads/                    # 上传文件目录
├── outputs/                    # 生成模型目录
├── start.sh                    # 启动脚本
├── run_demo.py                 # 测试脚本
├── docker-compose.yml          # Docker配置
└── requirements.txt            # 依赖列表
```

## 🌐 API接口

### REST API
- `POST /api/generate/text` - 文本生成
- `POST /api/generate/image` - 图片生成  
- `POST /api/generate/multimodal` - 多模态生成
- `GET /api/task/{task_id}` - 任务状态
- `GET /api/models` - 模型列表
- `GET /api/health` - 健康检查

### WebSocket
- 实时进度更新
- 任务状态通知
- 错误消息推送

## 🐳 Docker部署

```bash
# 构建和运行
docker-compose up --build

# 后台运行
docker-compose up -d

# 查看日志
docker-compose logs -f
```

## 🔍 故障排除

### 常见问题

1. **CUDA内存不足**
   ```bash
   # 设置环境变量强制使用CPU
   export DEVICE=cpu
   ```

2. **端口被占用**
   ```bash
   # 更改端口
   export PORT=8080
   ```

3. **依赖安装失败**
   ```bash
   # 使用国内镜像
   pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple/
   ```

4. **模型加载缓慢**
   - 首次运行会下载预训练模型
   - 建议使用GPU加速
   - 可离线下载模型到models/目录

### 性能优化

1. **GPU加速**: 安装CUDA和对应PyTorch版本
2. **内存优化**: 降低分辨率或批处理大小
3. **缓存**: 启用特征缓存减少重复计算
4. **并发**: 使用多个worker进程

## 📚 使用示例

### Python API调用
```python
import requests

# 文本生成
response = requests.post('http://localhost:5000/api/generate/text', 
                        json={'text': '一个蓝色的球体', 'method': 'multimodal'})
task_id = response.json()['task_id']

# 检查状态  
status = requests.get(f'http://localhost:5000/api/task/{task_id}')
print(status.json())
```

### 命令行使用
```bash
# 快速生成
python demo.py --prompt "a red sports car"

# 图片生成
python demo.py --image "path/to/image.jpg"
```

## 🎨 使用技巧

1. **文本描述**: 详细描述形状、颜色、材质和风格
2. **图片质量**: 使用清晰、对比度高的图片
3. **组合使用**: 多模态生成通常效果最好
4. **参数调节**: 根据需求选择质量和速度平衡

## 📞 获取帮助

- 查看日志文件: `logs/fast3d.log`
- 运行健康检查: `curl http://localhost:5000/api/health`
- 重启服务: `./start.sh dev`
- 清理缓存: 删除`uploads/`和`outputs/`目录

现在你可以开始使用Fast3D生成3D模型了！🎉