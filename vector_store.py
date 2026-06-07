import os
from dotenv import load_dotenv
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
import vision_extractor

# .env dosyasındaki değişkenleri yükle
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("UYARI: .env içerisinde GEMINI_API_KEY bulunamadı.")
else:
    # langchain-google-genai için GOOGLE_API_KEY çevresel değişkeni gereklidir.
    os.environ["GOOGLE_API_KEY"] = api_key

def process_and_store(markdown_text, db_path="./chroma_db", collection_name="vision_docs"):
    """
    Markdown metnini MarkdownHeaderTextSplitter ve RecursiveCharacterTextSplitter ile hibrit böler, 
    bunları vektörleştirip yerel ChromaDB veritabanında saklar.
    """
    if not markdown_text:
        print("Hata: Girdi metni boş veya geçersiz.")
        return None

    # 1. Başlıklara göre bölme (MarkdownHeaderTextSplitter)
    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]
    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    # Metni Document objelerine parçala
    md_header_splits = markdown_splitter.split_text(markdown_text)
    
    # 2. Karakter bazlı bölme (RecursiveCharacterTextSplitter)
    # Eğer parça 1000 karakterden uzunsa karakter bazlı bölecek
    chunk_size = 1000
    chunk_overlap = 100
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap
    )
    
    # Hibrit bölme işlemi
    final_splits = text_splitter.split_documents(md_header_splits)
    
    if not final_splits:
        print("Bölünmüş parça bulunamadı.")
        return None

    # 3. Vektörlere dönüştürme ve ChromaDB'ye kaydetme
    # İstenen model: 'models/text-embedding-004' (Yedek: 'models/gemini-embedding-001')
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    
    vectorstore = Chroma.from_documents(
        documents=final_splits,
        embedding=embeddings,
        persist_directory=db_path,
        collection_name=collection_name
    )
    
    # 4. Doğrulama için toplam parça sayısını terminale yazdır
    toplam_parca = len(final_splits)
    print(f"\n[BAŞARILI] Toplam {toplam_parca} parça (chunk) ChromaDB veritabanına ({db_path}) kaydedildi.")
    
    return vectorstore

if __name__ == "__main__":
    print("Test: vision_extractor.py kullanılarak dosyadan metin çıkarılıyor...")
    
    # vision_extractor dosyasındaki örnek testi kullanarak çıkarımı alıp vektöre gömüyoruz
    test_image_path = "WhatsApp Image 2019-11-21 at 12.16.48.jpeg"
    
    print(f"Vision Extractor çalıştırılıyor: {test_image_path}...")
    markdown_result = vision_extractor.extract_from_image(test_image_path)
    
    if markdown_result:
        print("Metin çıkarımı tamamlandı. Vektör veritabanına kayıt işlemi başlıyor...")
        process_and_store(markdown_result)
    else:
        print("Vision Extractor'dan metin alınamadığı için veritabanı işlemi iptal edildi.")
