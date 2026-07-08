# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os
import sys
import argparse
import logging
import queue
import shutil
import subprocess
import threading
logging.getLogger('matplotlib').setLevel(logging.WARNING)
from fastapi import FastAPI, UploadFile, Form, File, HTTPException, Query, Request
from fastapi.responses import Response, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import numpy as np
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append('{}/../../..'.format(ROOT_DIR))
sys.path.append('{}/../../../third_party/Matcha-TTS'.format(ROOT_DIR))
from cosyvoice.cli.cosyvoice import AutoModel
from cosyvoice.utils.file_utils import load_wav

DEFAULT_PROMPT_WAV = os.path.abspath('{}/../../../asset/hope_prompt.wav'.format(ROOT_DIR))
DEFAULT_PROMPT_TEXT = '许多昆虫有循光而行的本能，人类也是如此，只是我们称那道光为希望。'
COSYVOICE3_PROMPT_PREFIX = 'You are a helpful assistant.<|endofprompt|>'
SUPPORTED_FORMATS = {'pcm', 'wav', 'mp3', 'aac'}
FORMAT_MEDIA_TYPES = {
    'pcm': 'application/octet-stream',
    'wav': 'audio/wav',
    'mp3': 'audio/mpeg',
    'aac': 'audio/aac',
}

app = FastAPI()
# set cross region allowance
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"])


def generate_data(model_output):
    for i in model_output:
        tts_audio = (i['tts_speech'].detach().cpu().numpy() * (2 ** 15)).astype(np.int16).tobytes()
        yield tts_audio


def normalize_format(audio_format):
    audio_format = audio_format.lower()
    if audio_format not in SUPPORTED_FORMATS:
        raise HTTPException(status_code=400, detail='format must be one of: {}'.format(', '.join(sorted(SUPPORTED_FORMATS))))
    return audio_format


def parse_bool(value, name):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {'1', 'true', 'yes', 'on'}:
        return True
    if value in {'0', 'false', 'no', 'off'}:
        return False
    raise HTTPException(status_code=400, detail='{} must be a boolean'.format(name))


def ffmpeg_command(audio_format, sample_rate):
    if shutil.which('ffmpeg') is None:
        raise HTTPException(status_code=500, detail='ffmpeg is required for {} output'.format(audio_format))
    base_cmd = [
        'ffmpeg',
        '-loglevel', 'error',
        '-f', 's16le',
        '-ar', str(sample_rate),
        '-ac', '1',
        '-i', 'pipe:0',
        '-vn',
    ]
    if audio_format == 'wav':
        return base_cmd + ['-codec:a', 'pcm_s16le', '-f', 'wav', 'pipe:1']
    if audio_format == 'mp3':
        return base_cmd + ['-codec:a', 'libmp3lame', '-b:a', '64k', '-f', 'mp3', 'pipe:1']
    if audio_format == 'aac':
        return base_cmd + ['-codec:a', 'aac', '-b:a', '64k', '-f', 'adts', 'pipe:1']
    raise HTTPException(status_code=400, detail='unsupported ffmpeg format {}'.format(audio_format))


def transcode_stream(model_output, audio_format, sample_rate):
    proc = subprocess.Popen(
        ffmpeg_command(audio_format, sample_rate),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=0,
    )
    errors = queue.Queue(maxsize=1)

    def feed_pcm():
        try:
            for chunk in generate_data(model_output):
                proc.stdin.write(chunk)
        except Exception as exc:
            try:
                errors.put_nowait(exc)
            except queue.Full:
                pass
        finally:
            if proc.stdin:
                proc.stdin.close()

    writer = threading.Thread(target=feed_pcm, daemon=True)
    writer.start()
    try:
        while True:
            chunk = proc.stdout.read(4096)
            if not chunk:
                break
            yield chunk
        proc.wait()
        writer.join(timeout=1)
        if not errors.empty():
            raise errors.get()
    finally:
        if proc.poll() is None:
            proc.kill()
        if proc.stdout:
            proc.stdout.close()


def audio_body(model_output, audio_format):
    if audio_format == 'pcm':
        return b''.join(generate_data(model_output))
    return b''.join(transcode_stream(model_output, audio_format, cosyvoice.sample_rate))


def audio_response(model_output, audio_format, stream=True):
    audio_format = normalize_format(audio_format)
    headers = {'Content-Disposition': 'inline; filename="tts.{}"'.format(audio_format)}
    if not stream:
        return Response(audio_body(model_output, audio_format),
                        media_type=FORMAT_MEDIA_TYPES[audio_format],
                        headers=headers)
    if audio_format == 'pcm':
        return StreamingResponse(generate_data(model_output),
                                 media_type=FORMAT_MEDIA_TYPES[audio_format],
                                 headers=headers)
    return StreamingResponse(transcode_stream(model_output, audio_format, cosyvoice.sample_rate),
                             media_type=FORMAT_MEDIA_TYPES[audio_format],
                             headers=headers)


def default_prompt_text():
    if cosyvoice.__class__.__name__ == 'CosyVoice3':
        return COSYVOICE3_PROMPT_PREFIX + DEFAULT_PROMPT_TEXT
    return DEFAULT_PROMPT_TEXT


async def tts_request_params(request):
    tts_text = request.query_params.get('tts_text')
    audio_format = request.query_params.get('format', 'mp3')
    stream = request.query_params.get('stream', 'true')
    if request.method == 'POST':
        content_type = request.headers.get('content-type', '')
        if content_type.startswith('application/json'):
            body = await request.json()
        else:
            body = await request.form()
        tts_text = body.get('tts_text', tts_text)
        audio_format = body.get('format', audio_format)
        stream = body.get('stream', stream)
    if not tts_text:
        raise HTTPException(status_code=400, detail='tts_text is required')
    return str(tts_text), str(audio_format), parse_bool(stream, 'stream')


@app.get("/tts")
@app.post("/tts")
async def tts(request: Request):
    tts_text, audio_format, stream = await tts_request_params(request)
    model_output = cosyvoice.inference_zero_shot(tts_text, default_prompt_text(), DEFAULT_PROMPT_WAV)
    return audio_response(model_output, audio_format, stream=stream)


@app.get("/inference_sft")
@app.post("/inference_sft")
async def inference_sft(tts_text: str = Form(), spk_id: str = Form(), format: str = Query('pcm')):
    model_output = cosyvoice.inference_sft(tts_text, spk_id)
    return audio_response(model_output, format)


@app.get("/inference_zero_shot")
@app.post("/inference_zero_shot")
async def inference_zero_shot(tts_text: str = Form(), prompt_text: str = Form(), prompt_wav: UploadFile = File(), format: str = Query('pcm')):
    prompt_speech_16k = load_wav(prompt_wav.file, 16000)
    model_output = cosyvoice.inference_zero_shot(tts_text, prompt_text, (prompt_speech_16k, 16000))
    return audio_response(model_output, format)


@app.get("/inference_cross_lingual")
@app.post("/inference_cross_lingual")
async def inference_cross_lingual(tts_text: str = Form(), prompt_wav: UploadFile = File(), format: str = Query('pcm')):
    prompt_speech_16k = load_wav(prompt_wav.file, 16000)
    model_output = cosyvoice.inference_cross_lingual(tts_text, (prompt_speech_16k, 16000))
    return audio_response(model_output, format)


@app.get("/inference_instruct")
@app.post("/inference_instruct")
async def inference_instruct(tts_text: str = Form(), spk_id: str = Form(), instruct_text: str = Form(), format: str = Query('pcm')):
    model_output = cosyvoice.inference_instruct(tts_text, spk_id, instruct_text)
    return audio_response(model_output, format)


@app.get("/inference_instruct2")
@app.post("/inference_instruct2")
async def inference_instruct2(tts_text: str = Form(), instruct_text: str = Form(), prompt_wav: UploadFile = File(), format: str = Query('pcm')):
    prompt_speech_16k = load_wav(prompt_wav.file, 16000)
    model_output = cosyvoice.inference_instruct2(tts_text, instruct_text, (prompt_speech_16k, 16000))
    return audio_response(model_output, format)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port',
                        type=int,
                        default=50000)
    parser.add_argument('--model_dir',
                        type=str,
                        default='iic/CosyVoice2-0.5B',
                        help='local path or modelscope repo id')
    args = parser.parse_args()
    cosyvoice = AutoModel(model_dir=args.model_dir)
    uvicorn.run(app, host="0.0.0.0", port=args.port)
