# 已有 GPT-SoVITS 容器

首次部署请走[管理页](console.md)。这里供还需要独立 GPT-SoVITS v2 HTTP 服务的用户使用。容器运行单个常驻推理进程，只提供兼容接口，生命周期由 Docker 管理。要使用会话预热、闲时卸载、版本切换和网页管理，请走 Linux 用户服务路径。

## 保留已有数据

先在原目录记录 `docker compose ls` 和 `docker compose config --volumes` 的项目名及卷名。不要删除模型卷、参考音、旧镜像或有效的环境文件。此仓库默认 Compose 项目名为 `momo-tts`。项目名不一致时给所有命令加 `-p 原项目名`，避免创建空卷。请先备份数据，确认没有另一套同名服务正在使用这些卷。

## 使用单独容器

需要 Linux x86_64、Docker Compose、BuildKit、可用的 NVIDIA 驱动和 NVIDIA Container Toolkit。下面从仓库根目录开始。先检查环境配置，`.env` 只允许部署账号读取。

```sh
cd deploy/containers
umask 077
test -f .env || cp .env.example .env
```

用本地编辑器设置 `TTS_API_KEY`，例如填入在该主机上运行 `openssl rand -hex 32` 得到的值。不要提交这个文件。默认只监听本机回环地址。

```sh
docker compose config --quiet
docker compose build tts
docker compose run --rm models
docker compose up -d tts
docker compose ps
```

模型下载和验证只在显式执行 `models` 时发生。客户端选择 GPT-SoVITS，使用 `http://127.0.0.1:9880` 及上述合成密钥，上传授权语音和逐字原话，点击试听。远程客户端应使用 HTTPS 反向代理。停服用 `docker compose stop tts`，保留卷和现有密钥。

离线 HTTP 契约测试可从仓库根目录运行 `docker build --target contract-test -f deploy/containers/gpt-sovits.Dockerfile .`。构建会下载基础镜像和测试依赖，无需 GPU。它不检查模型是否能实际推理。
