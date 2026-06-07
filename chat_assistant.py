import os
import sys
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate

def initialize_chat_assistant():
    # .env içerisinden API anahtarlarını yükle
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    
    if not api_key:
        print("UYARI: .env içerisinde GEMINI_API_KEY bulunamadı.")
        sys.exit(1)
        
    os.environ["GOOGLE_API_KEY"] = api_key
    
    # 1. Embeddings ve Chroma Vectorstore Yükleme
    try:
        # User defined embedding model
        val_model_embed = "models/gemini-embedding-001"
        embeddings = GoogleGenerativeAIEmbeddings(model=val_model_embed)
        
        db_path = "./chroma_db"
        vectorstore = Chroma(
            persist_directory=db_path,
            embedding_function=embeddings,
            collection_name="vision_docs"
        )
    except Exception as e:
        print(f"Veritabanı yüklenirken hata oluştu: {e}")
        sys.exit(1)
        
    # 2. LLM Modelini Yükleme (gemini-1.5-pro)
    try:
        val_model_chat = "gemini-2.5-flash"
        llm = ChatGoogleGenerativeAI(model=val_model_chat, temperature=0, max_retries=2)
    except Exception as e:
        print(f"LLM başlatılırken hata oluştu: {e}")
        sys.exit(1)
        
    # 3. Prompt Template (Özel Eğitim Asistanı Kuralı)
    # Sisteme objektif olma ve sadece bağlamdaki verileri kullanıp bilgi uydurmama şartı koyulmuştur.
    prompt_template = """Sen objektif ve doğrudan konuşan profesyonel bir eğitim asistanısın. Kullanıcıya cevap verirken SADECE sana sağlanan bağlamdaki (context) verileri kullan. Eğer cevap bağlamda yoksa, kesinlikle bilgi uydurma ve doğrudan "Bu bilgi notlarda bulunmuyor" de.

Bağlam: {context}

Soru: {input}

Cevap:"""
    
    PROMPT = ChatPromptTemplate.from_template(prompt_template)
    
    # 4. LCEL RAG Zinciri (Chain) Kurulumu
    # create_retrieval_chain otomatik olarak "context" içerisinde kaynak dokümanları döndürür.
    combine_docs_chain = create_stuff_documents_chain(llm, PROMPT)
    qa_chain = create_retrieval_chain(vectorstore.as_retriever(), combine_docs_chain)
    
    return qa_chain

def run_terminal_interface():
    print("Eğitim Asistanı başlatılıyor...")
    qa_chain = initialize_chat_assistant()
    print("Asistan hazır! İlgili dökümanlara göre sorularınızı yanıtlayabilirim.")
    print("-" * 50)
    
    while True:
        kullanici_sorusu = input("\nSorunuzu girin (Çıkış için 'çıkış' yazın): ")
        
        # Çıkış işlemi denetimi
        if kullanici_sorusu.strip().lower() == "çıkış":
            print("Asistan sonlandırılıyor. İyi günler!")
            break
            
        if not kullanici_sorusu.strip():
            continue
            
        print("\nCevap aranıyor, lütfen bekleyiniz...")
        
        try:
            # Soru LLM'e iletiliyor
            result = qa_chain.invoke({"input": kullanici_sorusu})
            
            cevap = result.get("answer", "")
            kaynaklar = result.get("context", [])
            
            # CEVAP YAZDIRMA
            print("\n" + "="*40)
            print("ASİSTANIN CEVABI:")
            print("="*40)
            print(cevap)
            
            # DAYANILAN KAYNAK METİNLERİ YAZDIRMA
            print("\n" + "="*40)
            print("DAYANILAN KAYNAK METİNLER (Source Documents):")
            print("="*40)
            if kaynaklar:
                for i, doc in enumerate(kaynaklar):
                    print(f"--- Kaynak {i+1} ---")
                    print(doc.page_content.strip())
                    print("-" * 20)
            else:
                print("Herhangi bir kaynak bulunamadı.")
                
        except Exception as e:
            print(f"\nBir hata oluştu: {e}")
            print("\nNot: Daha önce fark edildiği üzere API anahtarınız 'gemini-1.5-pro' modeli veya 'models/embedding-001' modeli tarafında yetki kısıtlamasına (404/Quota) tabi tutulmuş olabilir.")
            print("Eğer sürekli model kaynaklı hata alırsanız kod içerisindeki:")
            print("- 'gemini-1.5-pro' satırını -> 'gemini-2.5-flash'")
            print("- 'models/embedding-001' satırını -> 'models/gemini-embedding-001' olarak güncelleyiniz.")

if __name__ == "__main__":
    run_terminal_interface()
