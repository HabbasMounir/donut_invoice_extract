from flask import Flask, request, jsonify
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
import torch
import json

app = Flask(__name__)

# Load the model and processor once at startup
print("Loading model...")
model = Qwen2VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2-VL-2B-Instruct",
    torch_dtype=torch.float16,
    device_map="auto"
)
processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct")
print("Model loaded successfully!")


def extract_invoice_from_text(raw_text: str):
    """Extract structured invoice data from raw text"""

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": f"""
You are an AI trained to extract structured invoice data from text.
Here is the raw extracted OCR text between <s_menu> tags:

{raw_text}

Now, extract and return only valid JSON with the following structure:
{{
    "invoice_number": "",
    "date": "",
    "vendor_name": "",
    "vendor_address": "",
    "customer_name": "",
    "customer_address": "",
    "items": [
        {{
            "description": "",
            "quantity": "",
            "unit_price": "",
            "total": ""
        }}
    ],
    "subtotal": "",
    "tax": "",
    "total_amount": "",
    "currency": ""
}}
If a field is missing, leave it as an empty string.
Respond with JSON only, no extra text.
"""
                }
            ]
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], padding=True, return_tensors="pt")
    inputs = inputs.to("cuda" if torch.cuda.is_available() else "cpu")

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=1024,
            temperature=0.1,
            do_sample=False
        )

    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]

    # Try to extract JSON from model output
    try:
        if '```json' in output_text:
            json_start = output_text.find('```json') + 7
            json_end = output_text.find('```', json_start)
            json_text = output_text[json_start:json_end].strip()
        elif '{' in output_text:
            json_start = output_text.find('{')
            json_end = output_text.rfind('}') + 1
            json_text = output_text[json_start:json_end]
        else:
            json_text = output_text

        invoice_data = json.loads(json_text)
    except json.JSONDecodeError:
        invoice_data = {
            "raw_text": output_text,
            "error": "Failed to parse model output as JSON"
        }

    return invoice_data


@app.route('/extract-invoice', methods=['POST'])
def extract_invoice():
    """API endpoint: receive raw_output and extract invoice data"""
    try:
        data = request.get_json()
        if not data or 'raw_output' not in data:
            return jsonify({
                "error": "Missing 'raw_output' field",
                "example": {"raw_output": "<s_menu>...</s_menu>"}
            }), 400

        raw_output = data['raw_output']
        result = extract_invoice_from_text(raw_output)

        return jsonify({"success": True, "data": result}), 200

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "healthy",
        "model": "Qwen2-VL-2B-Instruct",
        "message": "Server is running properly"
    }), 200


@app.route('/', methods=['GET'])
def home():
    return jsonify({
        "message": "Welcome to the Invoice OCR API",
        "endpoints": {
            "/extract-invoice": "POST - Extract invoice data from raw_output",
            "/health": "GET - Check server health"
        },
        "usage": {
            "method": "POST",
            "endpoint": "/extract-invoice",
            "body_example": {"raw_output": "<s_menu>...</s_menu>"}
        }
    }), 200


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
