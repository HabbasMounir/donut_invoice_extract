from transformers import DonutProcessor, VisionEncoderDecoderModel
from PIL import Image
import torch
import json
import os

# -----------
model_name = "naver-clova-ix/donut-base-finetuned-cord-v2"
processor = DonutProcessor.from_pretrained(model_name)
model = VisionEncoderDecoderModel.from_pretrained(model_name)

# -----------
image_path = "invoice.png"  
image = Image.open(image_path).convert("RGB")

# -----------
task_prompt = "<s_cord-v2>"
decoder_input_ids = processor.tokenizer(task_prompt, add_special_tokens=False, return_tensors="pt").input_ids
pixel_values = processor(image, return_tensors="pt").pixel_values

# -----------
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

outputs = model.generate(
    pixel_values.to(device),
    decoder_input_ids=decoder_input_ids.to(device),
    max_length=model.decoder.config.max_position_embeddings,
    early_stopping=True,
    pad_token_id=processor.tokenizer.pad_token_id,
    eos_token_id=processor.tokenizer.eos_token_id,
    use_cache=True,
    num_beams=1,
    bad_words_ids=[[processor.tokenizer.unk_token_id]],
    return_dict_in_generate=True,
)

# -----------
sequence = processor.batch_decode(outputs.sequences)[0]
sequence = sequence.replace(processor.tokenizer.eos_token, "").replace(processor.tokenizer.pad_token, "")
sequence = sequence.replace(task_prompt, "").strip()

try:
    data = json.loads(sequence)
except json.JSONDecodeError:
    data = {"raw_output": sequence}

# -----------
output_path = os.path.splitext(image_path)[0] + "_output.json"  # نفس اسم الصورة
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4, ensure_ascii=False)

print(f" {output_path}")
