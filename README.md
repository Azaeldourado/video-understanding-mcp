# 🎬 Video Understanding MCP

Servidor **MCP** que **interpreta vídeos localmente**: recebe um vídeo, extrai o
áudio, tira os prints (frames), transcreve com **Whisper** (local, gratuito) e
entrega tudo pronto para um agente de IA transformar em **texto**, **objetivo** ou
**plano**.

Sem publicação em Notion, sites ou qualquer outro lugar — o foco é só a
**análise e transcrição** do vídeo.

> Derivado do `/tutorial` (Tutorial Automator), enxugado para a etapa de
> interpretação e empacotado como MCP para ser adicionado a partir da URL pública
> deste repositório.

---

## O que ele faz

```
vídeo.mp4 ──▶ process_video ──▶ output/<nome>/
                                 ├── transcricao.txt            (fala transcrita)
                                 ├── transcricao_timestamps.txt (fala + timestamps)
                                 ├── audio.wav                  (áudio 16kHz mono)
                                 ├── frames/frame_0001.jpg ...  (prints da tela)
                                 └── metadata.json              (mapa frame↔timestamp)
```

O agente de IA lê esse material e sintetiza **TEXTO / OBJETIVO / PLANO**
(ver [`AGENTS.md`](AGENTS.md)).

### Tools MCP

| Tool | O que faz |
|------|-----------|
| `process_video` | Extrai áudio + frames e transcreve com Whisper |
| `list_outputs` | Lista os vídeos já processados |
| `read_transcription` | Lê a transcrição (com ou sem timestamps) |
| `read_metadata` | Lê metadados + mapa frame↔timestamp |
| `list_frames` | Lista os frames extraídos com seus timestamps |
| `crop_frame` | Recorta uma região de um frame (foco em botão/menu) |

---

## Pré-requisitos

- **Python 3.9+** e **ffmpeg** (`brew install ffmpeg` no macOS)
- **Node.js 18+**

## Instalação

```bash
git clone https://github.com/Azaeldourado/video-understanding-mcp.git
cd video-understanding-mcp

# 1) Pipeline Python (Whisper + Pillow)
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt

# 2) Servidor MCP
cd mcp-server && npm install && cd ..
```

Na primeira execução o modelo Whisper `large-v3` (~3 GB) é baixado automaticamente
para `.whisper_models/`.

## Adicionar como MCP no Claude Code

A partir da raiz do repositório clonado:

```bash
claude mcp add video-understanding -- node "$(pwd)/mcp-server/server.js"
```

Ou no `.mcp.json` / configuração de MCP do seu cliente:

```json
{
  "mcpServers": {
    "video-understanding": {
      "command": "node",
      "args": ["/caminho/para/video-understanding-mcp/mcp-server/server.js"]
    }
  }
}
```

> Se o Python não estiver em `.venv/bin/python3`, aponte-o com a variável de
> ambiente `VIDEO_MCP_PYTHON` (ex.: `"env": { "VIDEO_MCP_PYTHON": "/usr/bin/python3" }`).

---

## Uso direto (sem MCP)

```bash
export HF_HOME="$(pwd)/.hf_cache"
./.venv/bin/python3 process_video.py caminho/do/video.mp4 --language pt
```

Opções: `--fps 2` (vídeos dinâmicos), `--fps 0.5` (vídeos longos),
`--model medium` (mais rápido), `--language pt|en|es` (auto-detecta se omitido).

---

## Licença

[MIT](LICENSE) © Azael Dourado
