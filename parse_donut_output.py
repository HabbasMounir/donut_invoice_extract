import json
import re

def parse_donut_output_v2(raw_output):
    """
    Convert Donut output into a structured JSON format - Improved version
    """
    result = {
        "invoice_info": {},
        "client_info": {},
        "items": [],
        "totals": {}
    }
    
    # Extract all values from each tag
    all_nm = re.findall(r'<s_nm>(.*?)</s_nm>', raw_output)
    all_price = re.findall(r'<s_price>(.*?)</s_price>', raw_output)
    all_unitprice = re.findall(r'<s_unitprice>(.*?)</s_unitprice>', raw_output)
    all_cnt = re.findall(r'<s_cnt>(.*?)</s_cnt>', raw_output)
    
    # Clean up extra spaces
    all_nm = [x.strip() for x in all_nm]
    all_price = [x.strip() for x in all_price]
    all_unitprice = [x.strip() for x in all_unitprice]
    all_cnt = [x.strip() for x in all_cnt]
    
    # Extract invoice and client info from the beginning
    if len(all_nm) > 0:
        result["invoice_info"]["company_name"] = all_nm[0]
    if len(all_nm) > 1:
        result["invoice_info"]["address"] = all_nm[1]
    if len(all_nm) > 2:
        result["invoice_info"]["city"] = all_nm[2]
    if len(all_unitprice) > 0:
        result["invoice_info"]["date"] = all_unitprice[0]
    if len(all_cnt) > 0:
        result["client_info"]["name"] = all_cnt[0]
    
    # Find the invoice number
    numero_match = re.search(r'NUMERO.*?(\d{4})', raw_output)
    if numero_match:
        result["invoice_info"]["numero"] = numero_match.group(1)
    
    # Find client company info (SARL)
    client_match = re.search(r'SARL\s+([^<]+)', raw_output)
    if client_match:
        result["client_info"]["company"] = client_match.group(1).strip()
    
    # Extract products – look for patterns starting with C or c followed by numbers
    product_pattern = r'<s_nm>\s*([Cc]\d+)</s_nm><s_unitprice>\s*([\d,\.]+)</s_unitprice><s_cnt>\s*([\d,\.]+)</s_cnt><s_price>\s*([\d,\.]+)</s_price>'
    products = re.findall(product_pattern, raw_output)
    
    for product in products:
        item = {
            "reference": product[0].strip(),
            "unit_price": product[1].strip(),
            "quantity": product[2].strip(),
            "total_price": product[3].strip()
        }
        result["items"].append(item)
    
    # If no products found with the first method, try an alternative pattern
    if not result["items"]:
        alt_pattern = r'<s_nm>\s*([Cc]?\d+[,\.]?\d*)</s_nm>(?:.*?)<s_unitprice>\s*([\d,\.]+)</s_unitprice>(?:.*?)<s_cnt>\s*([\d,\.]+)</s_cnt>(?:.*?)<s_price>\s*([\d,\.]+)</s_price>'
        alt_products = re.findall(alt_pattern, raw_output, re.DOTALL)
        
        for product in alt_products:
            # Skip lines that don’t look like valid products
            if not re.match(r'^[Cc]\d+', product[0]):
                continue
            
            item = {
                "reference": product[0].strip(),
                "unit_price": product[1].strip(),
                "quantity": product[2].strip(),
                "total_price": product[3].strip()
            }
            result["items"].append(item)
    
    # Extract totals
    subtotal_match = re.search(r'<s_subtotal_price>\s*([\d,\.]+)</s_subtotal_price>', raw_output)
    if subtotal_match:
        result["totals"]["subtotal"] = subtotal_match.group(1).strip()
    
    # Find the total (last large number)
    all_prices = re.findall(r'([\d,\.]+)', raw_output)
    large_prices = [p for p in all_prices if len(p.replace(',', '').replace('.', '')) >= 5]
    if large_prices:
        result["totals"]["total"] = large_prices[-1]
    
    # Extract additional info
    # Article number (N'Art)
    art_match = re.search(r"N'Art\s*:\s*([\d]+)", raw_output)
    if art_match:
        result["invoice_info"]["article_number"] = art_match.group(1)
    
    # Payment method
    payment_match = re.search(r'Mode\s+de\s+paiement\s*:\s*([^<]+)', raw_output, re.IGNORECASE)
    if payment_match:
        result["invoice_info"]["payment_method"] = payment_match.group(1).strip()
    
    # Due date
    echeance_match = re.search(r'Date\s+Echeance\s*:\s*(\d+/\d+/\d+)', raw_output)
    if echeance_match:
        result["invoice_info"]["due_date"] = echeance_match.group(1)
    
    return result


# ----------- Read the generated file -----------
input_file = "invoice_output.json"

try:
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    raw_output = data.get("raw_output", "")
    
    if not raw_output:
        print("❌ No 'raw_output' field found in the file")
        exit()
    
    # ----------- Convert output -----------
    structured_data = parse_donut_output_v2(raw_output)
    
    # ----------- Save structured result -----------
    output_file = "invoice_structured.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(structured_data, f, indent=4, ensure_ascii=False)
    
    print(f"✅ Structured data successfully saved to: {output_file}")
    print("\n" + "="*60)
    print("📄 File content:")
    print("="*60)
    print(json.dumps(structured_data, indent=2, ensure_ascii=False))
    print("\n" + "="*60)
    print(f"📊 Extracted {len(structured_data['items'])} items")
    
except FileNotFoundError:
    print(f"❌ File {input_file} not found!")
except json.JSONDecodeError:
    print(f"❌ JSON reading error: {input_file}")
except Exception as e:
    print(f"❌ An error occurred: {str(e)}")
