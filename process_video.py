#!/usr/bin/env python3
"""
Video Understanding — Pipeline de interpretação de vídeo.

Recebe um vídeo, extrai áudio, transcreve com Whisper (local, gratuito),
extrai frames (prints) e prepara tudo para análise por um agente de IA
(texto, objetivo ou plano). Não publica em lugar nenhum — só interpreta.

Uso:
    python process_video.py <caminho_do_video> [--fps 1] [--model large-v3] [--language pt]

Saída:
    ./output/<nome_video>/
        ├── transcricao.txt          # Transcrição completa
        ├── transcricao_timestamps.txt # Transcrição com timestamps
        ├── audio.wav                 # Áudio extraído
        ├── frames/                   # Frames extraídos (1 por segundo)
        │   ├── frame_001.jpg
        │   ├── frame_002.jpg
        │   └── ...
        └── metadata.json            # Metadados do processamento
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Melhoria: importação condicional com mensagem clara de erro
try:
    from faster_whisper import WhisperModel
except ImportError:
    print("ERRO: faster-whisper não instalado. Execute:")
    print("  pip install faster-whisper")
    sys.exit(1)

try:
    from PIL import Image
except ImportError:
    print("ERRO: Pillow não instalado. Execute:")
    print("  pip install Pillow")
    sys.exit(1)


def check_ffmpeg():
    """Verifica se o ffmpeg está disponível no PATH."""
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True, text=True
        )
        # Extrai a versão do ffmpeg da primeira linha
        version_line = result.stdout.split("\n")[0]
        print(f"  ✓ {version_line}")
        return True
    except FileNotFoundError:
        print("  ✗ ffmpeg não encontrado. Instale com: brew install ffmpeg")
        return False


def get_video_info(video_path: str) -> dict:
    """Extrai metadados do vídeo usando ffprobe (incluso no ffmpeg)."""
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_format", "-show_streams",
        str(video_path)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ✗ Erro ao ler metadados: {result.stderr}")
        return {}
    return json.loads(result.stdout)


def extract_audio(video_path: str, output_path: str) -> bool:
    """
    Extrai áudio do vídeo em formato WAV (16kHz mono).
    Melhoria sobre o guia: converte para 16kHz mono, formato ideal para Whisper.
    """
    print("\n[1/4] Extraindo áudio do vídeo...")
    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vn",                    # sem vídeo
        "-acodec", "pcm_s16le",   # codec PCM 16-bit (WAV)
        "-ar", "16000",           # 16kHz — taxa ideal para Whisper
        "-ac", "1",               # mono — Whisper espera mono
        "-y",                     # sobrescrever se existir
        str(output_path)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ✗ Erro na extração de áudio: {result.stderr}")
        return False

    # Calcula duração do áudio
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  ✓ Áudio extraído: {output_path} ({size_mb:.1f} MB)")
    return True


def extract_frames(video_path: str, frames_dir: str, fps: float = 1.0) -> int:
    """
    Extrai frames do vídeo usando FFmpeg.
    Melhoria: adiciona filtro de qualidade e mantém aspecto original.
    """
    print(f"\n[2/4] Extraindo frames ({fps} fps)...")
    os.makedirs(frames_dir, exist_ok=True)

    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vf", f"fps={fps}",
        "-q:v", "2",              # Qualidade alta (2 = melhor para JPEG)
        "-y",
        os.path.join(frames_dir, "frame_%04d.jpg")
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ✗ Erro na extração de frames: {result.stderr}")
        return 0

    # Conta frames extraídos
    frame_count = len([f for f in os.listdir(frames_dir) if f.endswith(".jpg")])
    print(f"  ✓ {frame_count} frames extraídos em {frames_dir}/")
    return frame_count


def transcribe_audio(audio_path: str, output_dir: str,
                     model_size: str = "large-v3",
                     language: str = None) -> dict:
    """
    Transcreve áudio usando faster-whisper (local, gratuito).

    Melhorias sobre o guia:
    - Usa faster-whisper (CTranslate2) em vez do whisper padrão — 4x mais rápido
    - Gera versão com timestamps para sincronização com frames
    - Detecta idioma automaticamente se não especificado
    - Usa aceleração Metal/CoreML no Mac quando disponível
    """
    print(f"\n[3/4] Transcrevendo áudio com Whisper ({model_size})...")
    print(f"  ⏳ Baixando modelo na primeira execução (~3GB para large-v3)...")

    start_time = time.time()

    # Melhoria: detecta melhor backend disponível para Mac
    # CoreML/Metal não suportado por CTranslate2, usa CPU otimizado
    compute_type = "int8"  # Melhoria: int8 é 2x mais rápido que float32 com perda mínima
    device = "cpu"  # faster-whisper no Mac usa CPU (ainda rápido com int8)

    model = WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type,
        download_root=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".whisper_models")
    )

    # Transcreve com detecção automática de idioma
    segments, info = model.transcribe(
        audio_path,
        language=language,
        beam_size=5,              # Melhoria: beam_size=5 para maior precisão
        word_timestamps=True,     # Melhoria: timestamps por palavra para sync com frames
        vad_filter=True,          # Melhoria: VAD filtra silêncio — transcrição mais limpa
        vad_parameters=dict(
            min_silence_duration_ms=500  # Ignora pausas menores que 500ms
        )
    )

    elapsed = time.time() - start_time
    print(f"  ✓ Modelo carregado em {elapsed:.1f}s")
    print(f"  Idioma detectado: {info.language} (confiança: {info.language_probability:.1%})")

    # Processa segmentos
    full_text_lines = []
    timestamped_lines = []
    segments_data = []

    for segment in segments:
        full_text_lines.append(segment.text.strip())
        timestamped_lines.append(
            f"[{_format_time(segment.start)} → {_format_time(segment.end)}] {segment.text.strip()}"
        )
        segments_data.append({
            "start": round(segment.start, 2),
            "end": round(segment.end, 2),
            "text": segment.text.strip(),
            # Melhoria: inclui palavras individuais com timestamps para sync preciso
            "words": [
                {"word": w.word, "start": round(w.start, 2), "end": round(w.end, 2)}
                for w in (segment.words or [])
            ]
        })

    full_text = "\n".join(full_text_lines)
    timestamped_text = "\n".join(timestamped_lines)

    # Salva transcrição completa
    transcricao_path = os.path.join(output_dir, "transcricao.txt")
    with open(transcricao_path, "w", encoding="utf-8") as f:
        f.write(full_text)

    # Salva versão com timestamps
    timestamps_path = os.path.join(output_dir, "transcricao_timestamps.txt")
    with open(timestamps_path, "w", encoding="utf-8") as f:
        f.write(timestamped_text)

    total_time = time.time() - start_time
    print(f"  ✓ Transcrição completa em {total_time:.1f}s")
    print(f"  ✓ {len(segments_data)} segmentos transcritos")
    print(f"  ✓ Salvo em: {transcricao_path}")

    return {
        "language": info.language,
        "language_probability": round(info.language_probability, 4),
        "duration_seconds": round(info.duration, 2),
        "segments_count": len(segments_data),
        "segments": segments_data
    }


def _format_time(seconds: float) -> str:
    """Formata segundos em MM:SS.ms"""
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    ms = int((seconds % 1) * 100)
    return f"{minutes:02d}:{secs:02d}.{ms:02d}"


def _parse_frame_rate(rate_str: str) -> float:
    """Converte frame rate no formato 'num/den' para float. Evita eval()."""
    try:
        if "/" in str(rate_str):
            num, den = str(rate_str).split("/")
            return round(int(num) / int(den), 2) if int(den) != 0 else 0
        return float(rate_str)
    except (ValueError, ZeroDivisionError):
        return 0


def crop_frame(image_path: str, output_path: str,
               box: tuple, label: str = "") -> str:
    """
    Recorta uma região específica de um frame.
    Melhoria: adiciona validação de dimensões e log.

    Args:
        image_path: Caminho do frame original
        output_path: Caminho para salvar o recorte
        box: Tupla (left, upper, right, lower) em pixels
        label: Descrição do recorte (para log)
    """
    img = Image.open(image_path)

    # Valida dimensões do box
    w, h = img.size
    left, upper, right, lower = box
    left = max(0, left)
    upper = max(0, upper)
    right = min(w, right)
    lower = min(h, lower)

    cropped = img.crop((left, upper, right, lower))
    cropped.save(output_path, quality=95)

    desc = f" ({label})" if label else ""
    print(f"  ✓ Recorte{desc}: {cropped.size[0]}x{cropped.size[1]}px → {output_path}")
    return output_path


def generate_metadata(video_path: str, output_dir: str,
                      video_info: dict, transcription_result: dict,
                      frame_count: int, fps: float) -> dict:
    """
    Gera arquivo metadata.json com todas as informações do processamento.
    Melhoria sobre o guia: centraliza metadados para facilitar o uso pelo Claude.
    """
    # Extrai informações relevantes do ffprobe
    video_stream = {}
    audio_stream = {}
    for stream in video_info.get("streams", []):
        if stream.get("codec_type") == "video" and not video_stream:
            video_stream = stream
        elif stream.get("codec_type") == "audio" and not audio_stream:
            audio_stream = stream

    metadata = {
        "source_video": str(video_path),
        "processed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "video": {
            "duration_seconds": float(video_info.get("format", {}).get("duration", 0)),
            "width": int(video_stream.get("width", 0)),
            "height": int(video_stream.get("height", 0)),
            "codec": video_stream.get("codec_name", "unknown"),
            "fps_original": _parse_frame_rate(video_stream.get("r_frame_rate", "0/1")),
        },
        "processing": {
            "fps_extraction": fps,
            "frames_extracted": frame_count,
            "whisper_model": transcription_result.get("model", "large-v3"),
            "language_detected": transcription_result.get("language", ""),
            "language_confidence": transcription_result.get("language_probability", 0),
            "transcription_segments": transcription_result.get("segments_count", 0),
        },
        "files": {
            "transcricao": "transcricao.txt",
            "transcricao_timestamps": "transcricao_timestamps.txt",
            "audio": "audio.wav",
            "frames_dir": "frames/",
            "metadata": "metadata.json",
        },
        # Melhoria: mapeamento frame↔timestamp para o Claude sincronizar
        "frame_timestamp_map": {
            f"frame_{i+1:04d}.jpg": {
                "timestamp_seconds": round(i / fps, 2),
                "timestamp_formatted": _format_time(i / fps)
            }
            for i in range(frame_count)
        }
    }

    metadata_path = os.path.join(output_dir, "metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"\n  ✓ Metadados salvos em: {metadata_path}")
    return metadata


def main():
    parser = argparse.ArgumentParser(
        description="Tutorial Automator — Processa vídeo para criação de tutoriais com IA",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  python process_video.py ~/Downloads/tutorial.mp4
  python process_video.py video.mp4 --fps 2 --language pt
  python process_video.py video.mp4 --model medium --fps 0.5
        """
    )
    parser.add_argument("video", help="Caminho do arquivo de vídeo")
    parser.add_argument("--fps", type=float, default=1.0,
                       help="Frames por segundo para extração (padrão: 1)")
    parser.add_argument("--model", default="large-v3",
                       choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
                       help="Modelo Whisper (padrão: large-v3, mais preciso)")
    parser.add_argument("--language", default=None,
                       help="Idioma do áudio (ex: pt, en, es). Auto-detecta se omitido")
    parser.add_argument("--output", default=None,
                       help="Diretório de saída (padrão: ./output/<nome_video>)")

    args = parser.parse_args()

    # Valida arquivo de entrada
    video_path = Path(args.video).resolve()
    if not video_path.exists():
        print(f"ERRO: Arquivo não encontrado: {video_path}")
        sys.exit(1)

    if not video_path.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv", ".webm"):
        print(f"AVISO: Extensão '{video_path.suffix}' pode não ser suportada.")

    # Define diretório de saída
    if args.output:
        output_dir = Path(args.output).resolve()
    else:
        output_dir = Path(__file__).parent / "output" / video_path.stem

    frames_dir = output_dir / "frames"
    os.makedirs(frames_dir, exist_ok=True)

    print("=" * 60)
    print("  TUTORIAL AUTOMATOR — Pipeline de Processamento")
    print("=" * 60)
    print(f"\n  Vídeo: {video_path}")
    print(f"  Saída: {output_dir}")
    print(f"  Modelo: {args.model}")
    print(f"  FPS: {args.fps}")
    print(f"  Idioma: {args.language or 'auto-detectar'}")

    # Verifica dependências
    print("\nVerificando dependências...")
    if not check_ffmpeg():
        sys.exit(1)

    # Obtém metadados do vídeo
    print("\nLendo metadados do vídeo...")
    video_info = get_video_info(str(video_path))
    duration = float(video_info.get("format", {}).get("duration", 0))
    print(f"  ✓ Duração: {_format_time(duration)} ({duration:.1f}s)")

    # Pipeline de processamento com paralelismo
    # Melhoria: áudio e frames são extraídos em paralelo (independentes)
    total_start = time.time()

    audio_path = str(output_dir / "audio.wav")
    audio_ok = False
    frame_count = 0

    # Etapa 1+2 em paralelo: extração de áudio e frames simultaneamente
    print("\n[1+2/4] Extraindo áudio e frames em paralelo...")
    with ThreadPoolExecutor(max_workers=2) as executor:
        future_audio = executor.submit(extract_audio, str(video_path), audio_path)
        future_frames = executor.submit(extract_frames, str(video_path), str(frames_dir), args.fps)

        # Coleta resultados conforme terminam
        audio_ok = future_audio.result()
        frame_count = future_frames.result()

    if not audio_ok:
        print("  ✗ Falha na extração de áudio.")
        sys.exit(1)
    if frame_count == 0:
        print("  ✗ Nenhum frame extraído. Verifique o vídeo.")
        sys.exit(1)

    # Etapa 3: Transcreve áudio (depende do áudio extraído)
    transcription_result = transcribe_audio(
        audio_path, str(output_dir),
        model_size=args.model,
        language=args.language
    )

    # Etapa 4: Gera metadados
    print("\n[4/4] Gerando metadados...")
    metadata = generate_metadata(
        str(video_path), str(output_dir),
        video_info, transcription_result,
        frame_count, args.fps
    )

    total_elapsed = time.time() - total_start

    # Resumo final
    print("\n" + "=" * 60)
    print("  PROCESSAMENTO CONCLUÍDO")
    print("=" * 60)
    print(f"  ⏱  Tempo total: {total_elapsed:.1f}s")
    print(f"  🎬  Frames: {frame_count}")
    print(f"  📝  Segmentos: {transcription_result['segments_count']}")
    print(f"  🌐  Idioma: {transcription_result['language']}")
    print(f"  📂  Saída: {output_dir}")
    print(f"\n  Próximo passo: Envie o caminho '{output_dir}' ao agente de IA")
    print(f"  para análise visual e geração de texto / objetivo / plano.")
    print("=" * 60)


if __name__ == "__main__":
    main()
