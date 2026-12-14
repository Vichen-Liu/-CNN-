# CNN 人脸识别 Web 系统

这是原桌面项目的 Web 部署版本，提供：

- 浏览器摄像头实时预览和拍照识别；
- 上传本地图片识别；
- 显示预测人物、置信度和 Top-3 候选；
- 人工选择正确答案后立即纠正模型；
- 自动把纠正图片保存到 `data/faces/人物姓名`；
- 刷新模型时重新读取全部训练图片并更新人物特征库；
- 响应式页面，可在电脑和手机浏览器访问。

## 项目结构

```text
web_app/
├── app.py
├── requirements.txt
├── Dockerfile
├── Procfile
├── render.yaml
├── start_windows.bat
├── static/
│   ├── index.html
│   ├── style.css
│   └── app.js
├── models/
│   ├── face_detection_yunet_2023mar.onnx
│   └── face_recognition_sface_2021dec.onnx
└── data/
    └── faces/
        ├── Vichen/
        ├── 刘德华/
        ├── 周杰伦/
        ├── 林俊杰/
        ├── 王力宏/
        └── 陈奕迅/
```

## 本地运行

要求 Python 3.10 或更高版本。

```powershell
cd web_app
python -m pip install -r requirements.txt
python app.py
```

浏览器打开：

```text
http://127.0.0.1:7860
```

Windows 也可以直接双击：

```text
start_windows.bat
```

浏览器摄像头接口要求安全环境：

- 本地使用 `http://127.0.0.1:7860` 或 `http://localhost:7860` 可以正常打开摄像头；
- 云平台需要使用平台提供的 HTTPS 地址；
- 普通 HTTP 域名下浏览器通常会禁止摄像头，但仍可使用上传图片功能。

## Docker 运行

```powershell
docker build -t cnn-face-web .
docker run --rm -p 7860:7860 `
  -v "${PWD}/data:/app/data" `
  cnn-face-web
```

浏览器打开：

```text
http://127.0.0.1:7860
```

挂载 `data` 目录可以让用户纠正后新增的图片在容器重启后继续保留。

## 部署到 Render

1. 将整个 `web_app` 文件夹上传到 GitHub 仓库。
2. 在 Render 创建 **Web Service**。
3. 连接 GitHub 仓库。
4. 设置：

```text
Runtime: Python
Build Command: pip install -r requirements.txt
Start Command: python app.py
```

5. 部署完成后使用 Render 提供的 HTTPS 地址。

仓库已经包含 `render.yaml`，也可以直接通过 Blueprint 部署。

## 部署到其他平台

### Railway / Heroku 类平台

平台会读取 `Procfile`：

```text
web: python app.py
```

程序会自动读取平台设置的 `PORT` 环境变量。

### 通用服务器

在有 Python 3.11 的服务器上执行：

```bash
pip install -r requirements.txt
HOST=0.0.0.0 PORT=7860 python app.py
```

建议使用 Nginx 或 Caddy 配置 HTTPS 反向代理到 `127.0.0.1:7860`。

## 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `HOST` | `0.0.0.0` | 监听地址 |
| `PORT` | `7860` | 服务端口 |
| `FACE_DATA_DIR` | `data/faces` | 人物训练图片目录 |
| `FACE_MODEL_DIR` | `models` | YuNet 和 SFace 模型目录 |
| `FACE_UNKNOWN_THRESHOLD` | `0.20` | 低于此相似度时显示“未知人物” |

## 模型纠正流程

1. 上传或拍摄图片并等待识别。
2. 如果人物判断错误，在“模型纠正”区域选择正确人物。
3. 点击“确认纠正”。
4. 系统自动：
   - 裁剪清晰人脸；
   - 保存为 `data/faces/正确人物/web_feedback_时间.jpg`；
   - 立即把新图片加入当前模型特征库；
   - 用同一张图片重新预测并显示纠正后的结果。
5. 服务重启后，这张纠正图片仍会从 `data/faces` 中自动加载。

## 云端数据持久化

部分免费云平台会在重新部署或实例休眠后清空本地文件。如果需要长期保留网页纠正图片，请为云服务挂载持久化磁盘，或把 `data` 目录放到持久化存储中。

本项目默认路径已经支持挂载：

```text
/app/data
```

也可以设置 `FACE_DATA_DIR` 指向持久化目录。
