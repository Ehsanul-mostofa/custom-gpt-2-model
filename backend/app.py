import torch
import torch.nn as nn
from transformers import (
    GPT2Tokenizer,
    GPT2Model,
    GPT2Config,
    GPT2LMHeadModel
)
from flask import Flask, request, jsonify, send_from_directory
import psutil
import os

# -- Early Exit Classifier --

class EarlyExitClassifier(nn.Module):
    def __init__(self, hidden_size, vocab_size):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, vocab_size)
        )

    def forward(self, hidden_states):
        return self.classifier(hidden_states)

# -- Load Early Exit model components --

early_exit_tokenizer = GPT2Tokenizer.from_pretrained('./early_exit_model')
early_exit_tokenizer.pad_token = early_exit_tokenizer.eos_token  # set pad_token

config = GPT2Config.from_pretrained('gpt2', output_hidden_states=True)
gpt2_base = GPT2Model.from_pretrained('gpt2', config=config)
gpt2_base.eval()

hidden_size = config.hidden_size
vocab_size = early_exit_tokenizer.vocab_size
classifier = EarlyExitClassifier(hidden_size, vocab_size)
classifier.load_state_dict(torch.load('./early_exit_model/classifier.pt', map_location='cpu'))
classifier.eval()

gpt2_lm = GPT2LMHeadModel.from_pretrained('gpt2')
gpt2_lm.eval()

# -- Load fine-tuned GPT2 model and tokenizer --

finetune_tokenizer = GPT2Tokenizer.from_pretrained('./saved_model')
finetune_tokenizer.pad_token = finetune_tokenizer.eos_token

finetune_model = GPT2LMHeadModel.from_pretrained('./saved_model')
finetune_model.eval()

# -- Helper function to get current process memory usage in MB --

def get_process_memory_mb():
    process = psutil.Process(os.getpid())
    mem_bytes = process.memory_info().rss  # Resident Set Size
    mem_mb = mem_bytes / (1024 ** 2)
    return mem_mb

# -- Early exit generate function --

def early_exit_generate(prompt, threshold=0.8):
    inputs = early_exit_tokenizer(
        prompt, return_tensors='pt',
        padding='max_length', max_length=64, truncation=True
    )
    input_ids = inputs.input_ids
    attention_mask = inputs.attention_mask

    with torch.no_grad():
        outputs = gpt2_base(**inputs)
        block9_hidden = outputs.hidden_states[10]  # 11th block

        logits = classifier(block9_hidden[:, -1, :])
        probs = torch.softmax(logits, dim=-1)
        confidence, predicted_token = torch.max(probs, dim=-1)

    if confidence.item() > threshold:
        predicted_text = early_exit_tokenizer.decode(predicted_token)
        return f"[Early Exit] {predicted_text}"
    else:
        with torch.no_grad():
            generated_ids = gpt2_lm.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=50,
                do_sample=True,
                temperature=0.7,
                pad_token_id=early_exit_tokenizer.eos_token_id
            )
        return early_exit_tokenizer.decode(generated_ids[0], skip_special_tokens=True)

# -- Fine-tuned GPT2 generate function --

def finetune_generate(prompt):
    inputs = finetune_tokenizer(
        prompt, return_tensors='pt',
        padding='max_length', max_length=64, truncation=True
    )
    input_ids = inputs.input_ids
    attention_mask = inputs.attention_mask

    with torch.no_grad():
        generated_ids = finetune_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=50,
            do_sample=True,
            temperature=0.7,
            pad_token_id=finetune_tokenizer.eos_token_id
        )
    return finetune_tokenizer.decode(generated_ids[0], skip_special_tokens=True)

# -- Flask app setup --

app = Flask(__name__, static_folder="../frontend")

@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/<path:filename>')
def serve_static(filename):
    return send_from_directory(app.static_folder, filename)

@app.route('/inference', methods=['POST'])
def inference():
    data = request.json
    prompt = data.get('prompt', '')
    model_type = data.get('model', 'finetuned')

    if not prompt:
        return jsonify({'error': 'Prompt is required'}), 400

    mem_before = get_process_memory_mb()

    if model_type == 'earlyexit':
        response_text = early_exit_generate(prompt)
    elif model_type == 'finetuned':
        response_text = finetune_generate(prompt)
    else:
        return jsonify({'error': 'Unknown model type'}), 400

    mem_after = get_process_memory_mb()
    peak_memory_mb = mem_after - mem_before
    if peak_memory_mb < 0:
        peak_memory_mb = 0.0

    # Example static energy usage value (can be updated based on real measurements)
    energy_consumption_kg = 0.00085

    return jsonify({
        'response': response_text,
        'usage': [{"layer": "Total Model", "memory": f"{peak_memory_mb:.2f}"}],
        'energy': f'{energy_consumption_kg} kg CO₂'
    })

if __name__ == '__main__':
    app.run(debug=True)
