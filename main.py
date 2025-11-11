from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image
from transformers import LayoutLMv2Processor, LayoutLMv2ForTokenClassification
import torch
import pytesseract
import numpy as np
import io

app = FastAPI()

# Initialize LayoutLM processor and model
processor = LayoutLMv2Processor.from_pretrained("microsoft/layoutlmv2-base-uncased")
model = LayoutLMv2ForTokenClassification.from_pretrained("microsoft/layoutlmv2-base-uncased", num_labels=13)

# Define label mapping
id2label = {0: "O", 1: "B-COMPANY", 2: "I-COMPANY", 3: "B-DATE", 4: "I-DATE",
           5: "B-TOTAL", 6: "I-TOTAL", 7: "B-INVOICE_NUM", 8: "I-INVOICE_NUM",
           9: "B-ITEM", 10: "I-ITEM", 11: "B-ADDRESS", 12: "I-ADDRESS"}

# Set model to evaluation mode
model.eval()

def extract_text_and_boxes(image):
    # Convert PIL Image to numpy array
    image_np = np.array(image)
    
    # Use Tesseract to get text and bounding boxes
    ocr_data = pytesseract.image_to_data(image_np, output_type=pytesseract.Output.DICT)
    
    words = []
    boxes = []
    
    for i in range(len(ocr_data['text'])):
        text = ocr_data['text'][i].strip()
        if text:
            x = ocr_data['left'][i]
            y = ocr_data['top'][i]
            w = ocr_data['width'][i]
            h = ocr_data['height'][i]
            words.append(text)
            boxes.append([x, y, x + w, y + h])
    
    return words, boxes

def normalize_boxes(boxes, image_size):
    width, height = image_size
    normalized_boxes = []
    for box in boxes:
        x1, y1, x2, y2 = box
        normalized_boxes.append([
            int(1000 * (x1 / width)),
            int(1000 * (y1 / height)),
            int(1000 * (x2 / width)),
            int(1000 * (y2 / height))
        ])
    return normalized_boxes

def parse_entities(words, labels):
    entities = {
        "invoice_number": "",
        "date": "",
        "total_amount": "",
        "vendor": ""
    }
    
    current_entity = None
    current_text = []
    
    for word, label in zip(words, labels):
        if label.startswith("B-"):
            if current_entity:
                text = " ".join(current_text)
                if current_entity == "COMPANY":
                    entities["vendor"] = text
                elif current_entity == "INVOICE_NUM":
                    entities["invoice_number"] = text
                elif current_entity == "DATE":
                    entities["date"] = text
                elif current_entity == "TOTAL":
                    entities["total_amount"] = text
            current_entity = label[2:]
            current_text = [word]
        elif label.startswith("I-") and current_entity == label[2:]:
            current_text.append(word)
        elif label == "O" and current_entity:
            text = " ".join(current_text)
            if current_entity == "COMPANY":
                entities["vendor"] = text
            elif current_entity == "INVOICE_NUM":
                entities["invoice_number"] = text
            elif current_entity == "DATE":
                entities["date"] = text
            elif current_entity == "TOTAL":
                entities["total_amount"] = text
            current_entity = None
            current_text = []
    
    return entities

@app.post("/process_invoice/")
async def process_invoice(file: UploadFile = File(...)):
    try:
        # Read and process the image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Extract text and bounding boxes using OCR
        words, boxes = extract_text_and_boxes(image)
        
        if not words:
            raise HTTPException(status_code=400, detail="No text detected in the image")
        
        # Normalize bounding boxes
        normalized_boxes = normalize_boxes(boxes, image.size)
        
        # Process through LayoutLM
        encoding = processor(
            image,
            words,
            boxes=normalized_boxes,
            return_tensors="pt",
            padding="max_length",
            truncation=True
        )
        
        # Get predictions
        with torch.no_grad():
            outputs = model(**encoding)
            predictions = outputs.logits.argmax(-1).squeeze().tolist()
        
        # Convert predictions to labels
        predicted_labels = [id2label[pred] for pred in predictions[:len(words)]]
        
        # Extract structured data
        invoice_data = parse_entities(words, predicted_labels)
        
        return {
            "status": "success",
            "invoice_data": invoice_data,
            "detected_words": words,
            "labels": predicted_labels
        }
    
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)