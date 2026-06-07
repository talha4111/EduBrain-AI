import os
from dotenv import load_dotenv
import google.generativeai as genai
from pdf2image import convert_from_path
from PIL import Image

# .env dosyasındaki değişkenleri yükle
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("UYARI: .env içerisinde GEMINI_API_KEY bulunamadı.")
else:
    genai.configure(api_key=api_key)

# Gemini 2.0 Flash modelini başlatıyoruz
MODEL_NAME = "gemini-2.0-flash"
poppler_path = './poppler_bin/bin'

def get_model():
    return genai.GenerativeModel(MODEL_NAME)

def extract_from_image(image_path):
    """Görselden Markdown formatında yapılandırılmış içerik çıkarır."""
    try:
        with Image.open(image_path) as img:
            model = get_model()
            prompt = "Bu görseldeki kilit bilgileri, yazıları, tabloları veya diyagramları detaylıca analiz edip net bir yapı ile Markdown formatında çıkar."
            response = model.generate_content([prompt, img])
            return response.text
    except Exception as e:
        print(f"Görsel işlenirken hata oluştu: {e}")
        return None

def extract_from_pdf(pdf_path):
    """PDF dosyasındaki tüm sayfaları işleyip Markdown formatında yapılandırılmış içerik çıkarır."""
    try:
        # PDF'i resimlere dönüştürürken tanımlanan poppler_path kullanılıyor
        images = convert_from_path(pdf_path, poppler_path=poppler_path)
        model = get_model()
        
        full_markdown = ""
        prompt = "Bu sayfadaki yazıları, tabloları ve görsel ögeleri detaylıca analiz ederek tam metni ve yapıyı Markdown formatında aktar."
        
        for i, img in enumerate(images):
            print(f"Sayfa {i+1} işleniyor...")
            response = model.generate_content([prompt, img])
            full_markdown += f"\n\n## Sayfa {i+1}\n\n{response.text}"
            
        return full_markdown
    except Exception as e:
        print(f"PDF işlenirken hata oluştu (Poppler yolu: {poppler_path}): {e}")
        return None

if __name__ == "__main__":
    print(f"Vision Extractor başlatıldı. Poppler yolu: {poppler_path}")
    print("Dosya PDF ve Görsel içeriklerinden Gemini 1.5 Pro kullanarak Markdown formatında çıkarım yapmak üzere hazır.")
    
    test_image_path = "WhatsApp Image 2019-11-21 at 12.16.48.jpeg"
    print(f"\nTest dosyası işleniyor: {test_image_path}")
    result = extract_from_image(test_image_path)
    
    if result:
        print("\n=== ÇIKARILAN İÇERİK ===\n")
        print(result)
        print("\n========================\n")
    else:
        print("Çıkarım yapılamadı.")
