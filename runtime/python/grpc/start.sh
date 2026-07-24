MODEL_DIR="/home/spfx/.cache/modelscope/hub/FunAudioLLM/Fun-CosyVoice3-0___5B-2512/"
MAX_CONC=8

source ~/Cosyvoice/.venv/bin/activate

python server.py --port 50099 --model_dir "$MODEL_DIR" --max_conc "$MAX_CONC"

