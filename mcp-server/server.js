#!/usr/bin/env node
/**
 * Video Understanding — MCP Server
 *
 * Expõe tools para INTERPRETAR vídeos: extrai áudio, frames (prints) e
 * transcreve com Whisper localmente. Não publica em Notion nem em nenhum
 * outro lugar — o objetivo é só a análise/transcrição do vídeo.
 *
 * Tools disponíveis:
 *   - process_video: Extrai áudio, frames e transcreve com Whisper
 *   - list_outputs: Lista vídeos já processados
 *   - read_transcription: Lê a transcrição de um vídeo processado
 *   - read_metadata: Lê metadados (inclui mapa frame↔timestamp)
 *   - list_frames: Lista frames extraídos com seus timestamps
 *   - crop_frame: Recorta região específica de um frame
 */

import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";
import { execFile } from "child_process";
import { promisify } from "util";
import fs from "fs/promises";
import path from "path";

const execFileAsync = promisify(execFile);

// Resolve o diretório base do projeto (um nível acima do mcp-server/)
const PROJECT_DIR = path.resolve(new URL(".", import.meta.url).pathname, "..");
// ponytail: env override para o Python; default é o .venv do repo
const VENV_PYTHON = process.env.VIDEO_MCP_PYTHON || path.join(PROJECT_DIR, ".venv", "bin", "python3");
const OUTPUT_DIR = path.join(PROJECT_DIR, "output");

const server = new McpServer(
    {
        name: "video-understanding",
        version: "1.0.0",
    },
    {
        instructions:
            "Interpreta vídeos localmente (sem publicar em lugar nenhum). Fluxo: " +
            "1) process_video para extrair áudio, frames (prints) e transcrever com Whisper; " +
            "2) read_transcription + read_metadata + list_frames para reunir o material; " +
            "3) leia os frames-chave (imagens .jpg) e a transcrição e sintetize o resultado " +
            "em TEXTO (resumo do que acontece), OBJETIVO (o que o vídeo quer ensinar/fazer) " +
            "ou PLANO (passos numerados). Use o mapa frame↔timestamp do metadata para " +
            "alinhar cada print ao momento certo da transcrição.",
    }
);

// ─── Tool: process_video ────────────────────────────────────────
// Processa um vídeo: extrai áudio, frames e transcreve com Whisper
server.tool(
    "process_video",
    "Interpreta um vídeo: extrai áudio (WAV 16kHz), frames (JPG) e transcreve com Whisper large-v3 localmente. Retorna caminho do output.",
    {
        video_path: z.string().describe("Caminho absoluto do arquivo de vídeo (.mp4, .mov, .avi, .mkv, .webm)"),
        fps: z.number().default(1).describe("Frames por segundo para extração (padrão: 1)"),
        language: z.string().optional().describe("Idioma do áudio (pt, en, es). Auto-detecta se omitido"),
        model: z.string().default("large-v3").describe("Modelo Whisper (tiny, base, small, medium, large-v2, large-v3)"),
    },
    async ({ video_path, fps, language, model }) => {
        try {
            // Monta argumentos do script
            const args = [
                path.join(PROJECT_DIR, "process_video.py"),
                video_path,
                "--fps", String(fps),
                "--model", model,
            ];
            if (language) {
                args.push("--language", language);
            }

            // Configura environment para HuggingFace cache
            const env = {
                ...process.env,
                HF_HOME: path.join(PROJECT_DIR, ".hf_cache"),
                HF_HUB_CACHE: path.join(PROJECT_DIR, ".hf_cache", "hub"),
                XDG_CACHE_HOME: path.join(PROJECT_DIR, ".hf_cache"),
            };

            // Executa o script de processamento (timeout: 10 min)
            const { stdout, stderr } = await execFileAsync(VENV_PYTHON, args, {
                env,
                timeout: 600000,
                maxBuffer: 10 * 1024 * 1024,
            });

            return {
                content: [{ type: "text", text: stdout || stderr }],
            };
        } catch (error) {
            return {
                content: [{ type: "text", text: `Erro ao processar vídeo: ${error.message}\n${error.stderr || ""}` }],
                isError: true,
            };
        }
    }
);

// ─── Tool: list_outputs ─────────────────────────────────────────
// Lista vídeos já processados
server.tool(
    "list_outputs",
    "Lista todos os vídeos já processados no diretório output/",
    {},
    async () => {
        try {
            const entries = await fs.readdir(OUTPUT_DIR, { withFileTypes: true });
            const dirs = entries
                .filter((e) => e.isDirectory())
                .map((e) => e.name);

            if (dirs.length === 0) {
                return { content: [{ type: "text", text: "Nenhum vídeo processado ainda." }] };
            }

            // Para cada output, lê metadados básicos
            const resultados = [];
            for (const dir of dirs) {
                const metaPath = path.join(OUTPUT_DIR, dir, "metadata.json");
                try {
                    const meta = JSON.parse(await fs.readFile(metaPath, "utf-8"));
                    resultados.push({
                        nome: dir,
                        duracao: meta.video?.duration_seconds || 0,
                        frames: meta.processing?.frames_extracted || 0,
                        idioma: meta.processing?.language_detected || "?",
                        processado_em: meta.processed_at || "?",
                    });
                } catch {
                    resultados.push({ nome: dir, status: "metadados não encontrados" });
                }
            }

            return {
                content: [{ type: "text", text: JSON.stringify(resultados, null, 2) }],
            };
        } catch (error) {
            return {
                content: [{ type: "text", text: `Erro ao listar outputs: ${error.message}` }],
                isError: true,
            };
        }
    }
);

// ─── Tool: read_transcription ───────────────────────────────────
// Lê a transcrição de um vídeo processado
server.tool(
    "read_transcription",
    "Lê a transcrição de um vídeo já processado. Retorna texto limpo ou com timestamps.",
    {
        video_name: z.string().describe("Nome do diretório em output/ (ex: 'demo-onboarding')"),
        with_timestamps: z.boolean().default(false).describe("Se true, retorna versão com timestamps"),
    },
    async ({ video_name, with_timestamps }) => {
        try {
            const filename = with_timestamps ? "transcricao_timestamps.txt" : "transcricao.txt";
            const filepath = path.join(OUTPUT_DIR, video_name, filename);
            const content = await fs.readFile(filepath, "utf-8");
            return { content: [{ type: "text", text: content }] };
        } catch (error) {
            return {
                content: [{ type: "text", text: `Erro ao ler transcrição: ${error.message}` }],
                isError: true,
            };
        }
    }
);

// ─── Tool: read_metadata ────────────────────────────────────────
// Lê metadados completos de um vídeo processado
server.tool(
    "read_metadata",
    "Lê metadados completos de um vídeo processado, incluindo mapa frame↔timestamp para sincronização.",
    {
        video_name: z.string().describe("Nome do diretório em output/"),
    },
    async ({ video_name }) => {
        try {
            const filepath = path.join(OUTPUT_DIR, video_name, "metadata.json");
            const content = await fs.readFile(filepath, "utf-8");
            return { content: [{ type: "text", text: content }] };
        } catch (error) {
            return {
                content: [{ type: "text", text: `Erro ao ler metadados: ${error.message}` }],
                isError: true,
            };
        }
    }
);

// ─── Tool: list_frames ──────────────────────────────────────────
// Lista frames extraídos
server.tool(
    "list_frames",
    "Lista todos os frames extraídos de um vídeo processado com seus timestamps correspondentes.",
    {
        video_name: z.string().describe("Nome do diretório em output/"),
    },
    async ({ video_name }) => {
        try {
            const framesDir = path.join(OUTPUT_DIR, video_name, "frames");
            const files = await fs.readdir(framesDir);
            const frames = files.filter((f) => f.endsWith(".jpg")).sort();

            // Lê mapa de timestamps do metadata
            const metaPath = path.join(OUTPUT_DIR, video_name, "metadata.json");
            let frameMap = {};
            try {
                const meta = JSON.parse(await fs.readFile(metaPath, "utf-8"));
                frameMap = meta.frame_timestamp_map || {};
            } catch { /* sem metadata, retorna só lista */ }

            const result = frames.map((f) => ({
                arquivo: f,
                caminho: path.join(framesDir, f),
                timestamp: frameMap[f]?.timestamp_formatted || "?",
            }));

            return { content: [{ type: "text", text: JSON.stringify(result, null, 2) }] };
        } catch (error) {
            return {
                content: [{ type: "text", text: `Erro ao listar frames: ${error.message}` }],
                isError: true,
            };
        }
    }
);

// ─── Tool: crop_frame ───────────────────────────────────────────
// Recorta região específica de um frame usando Pillow
server.tool(
    "crop_frame",
    "Recorta uma região específica de um frame para focar em uma área da UI (menu, botão, etc).",
    {
        frame_path: z.string().describe("Caminho absoluto do frame a recortar"),
        left: z.number().describe("Coordenada X esquerda do recorte"),
        top: z.number().describe("Coordenada Y superior do recorte"),
        right: z.number().describe("Coordenada X direita do recorte"),
        bottom: z.number().describe("Coordenada Y inferior do recorte"),
        output_name: z.string().optional().describe("Nome do arquivo de saída (padrão: recorte_<original>.jpg)"),
    },
    async ({ frame_path, left, top, right, bottom, output_name }) => {
        try {
            const outputPath = output_name
                ? path.join(path.dirname(frame_path), output_name)
                : path.join(path.dirname(frame_path), `recorte_${path.basename(frame_path)}`);

            // Recorta via Pillow, passando parâmetros por argv (nunca interpolar caminho no código)
            const script = [
                "import sys",
                "from PIL import Image",
                "src, dst, l, t, r, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])",
                "img = Image.open(src)",
                "w, h = img.size",
                "box = (max(0, l), max(0, t), min(w, r), min(h, b))",
                "cropped = img.crop(box)",
                "cropped.save(dst, quality=95)",
                "print(f'Recortado: {cropped.size[0]}x{cropped.size[1]}px -> {dst}')",
            ].join("\n");

            const { stdout } = await execFileAsync(VENV_PYTHON, [
                "-c", script,
                frame_path, outputPath,
                String(left), String(top), String(right), String(bottom),
            ]);
            return { content: [{ type: "text", text: stdout.trim() }] };
        } catch (error) {
            return {
                content: [{ type: "text", text: `Erro ao recortar: ${error.message}` }],
                isError: true,
            };
        }
    }
);

// ─── Inicializa o servidor ──────────────────────────────────────
async function main() {
    const transport = new StdioServerTransport();
    await server.connect(transport);
}

main().catch(console.error);
