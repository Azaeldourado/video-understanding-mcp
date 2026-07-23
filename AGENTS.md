# Instruções para o agente de IA

Este projeto **interpreta vídeos** — não publica nada. Depois de `process_video`,
use os arquivos de saída para sintetizar UM dos formatos abaixo (o que o usuário pedir):

- **TEXTO** — resumo corrido do que acontece no vídeo (fala + tela).
- **OBJETIVO** — em 1–3 frases, o que o vídeo quer ensinar ou demonstrar.
- **PLANO** — passos numerados, cada passo com o timestamp e o print correspondente.

## Fluxo recomendado

1. `process_video(video_path, fps, language?)` → gera `output/<nome>/`.
2. `read_transcription(video_name, with_timestamps=true)` → a fala com timestamps.
3. `read_metadata(video_name)` → o mapa `frame_timestamp_map` (frame ↔ segundo).
4. `list_frames(video_name)` → os prints com seus timestamps.
5. Leia (Read) os frames-chave — troca de tela, clique, menu aberto, ação
   importante — e cruze com a transcrição pelo timestamp.
6. Escreva o TEXTO / OBJETIVO / PLANO. **Não invente** o que não está no vídeo.

## Ajuste (calibração)

- `--fps 2` para vídeos muito dinâmicos; `--fps 0.5` para vídeos longos (>5 min).
- `--model medium` para processar mais rápido; `large-v3` (padrão) para mais precisão.
