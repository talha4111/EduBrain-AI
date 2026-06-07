import os
import streamlit as st
import tempfile
import time
from dotenv import load_dotenv

# Langchain ve Google GenAI importları
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_classic.memory import ConversationBufferMemory

# Yardımcı modülümüz (Görüntüden/PDF'den markdown çıkarmak için)
import vision_extractor
import vector_store

# --- Page Config ---
st.set_page_config(page_title="EduBrain AI", page_icon="🧠", layout="wide")

# --- Initialize Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = []
    
if "msgs" not in st.session_state:
    st.session_state.msgs = StreamlitChatMessageHistory(key="special_app_key")
    
if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(memory_key="history", chat_memory=st.session_state.msgs, return_messages=True)
    
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()

# --- Yardımcı Fonksiyonlar ---
def check_api_keys():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        st.error("⚠️ .env içerisinde GEMINI_API_KEY bulunamadı!")
        st.stop()
    os.environ["GOOGLE_API_KEY"] = api_key
    return api_key

def load_or_create_db():
    try:
        val_model_embed = "models/gemini-embedding-001"
        embeddings = GoogleGenerativeAIEmbeddings(model=val_model_embed)
        db_path = "./chroma_db"
        
        # Eğer chroma_db varsa yükle, yoksa boş dönecektir
        if os.path.exists(db_path) and os.path.isdir(db_path):
            return Chroma(
                persist_directory=db_path,
                embedding_function=embeddings,
                collection_name="vision_docs"
            )
    except Exception as e:
        st.error(f"Veritabanı yüklenirken hata: {e}")
    return None

def initialize_rag_chain(vectorstore):
    if not vectorstore:
        return None
        
    try:
        val_model_chat = "gemini-2.0-flash"
        llm = ChatGoogleGenerativeAI(model=val_model_chat, temperature=0, max_retries=2)
        
        # Hafıza destekli Prompt Template
        prompt_template = """Sen objektif ve doğrudan konuşan profesyonel bir eğitim asistanısın. Kullanıcıya cevap verirken SADECE sana sağlanan bağlamdaki (context) verileri kullan. Eğer cevap bağlamda yoksa, kesinlikle bilgi uydurma ve doğrudan "Bu bilgi notlarda bulunmuyor" de.

Bağlam: {context}

Soru: {input}

Cevap:"""
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", prompt_template),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}")
        ])
        
        combine_docs_chain = create_stuff_documents_chain(llm, prompt)
        qa_chain = create_retrieval_chain(vectorstore.as_retriever(search_kwargs={"k": 5}), combine_docs_chain)
        
        return qa_chain
        
    except Exception as e:
        st.error(f"RAG Zinciri oluşturulurken hata: {e}")
        return None

# --- Ana Arayüz (UI) ---
def main():
    st.title("🧠 EduBrain AI")
    st.markdown("Eğitim dökümanlarınızı (PDF, Görsel) yükleyip, bağlama duyarlı olarak asistan ile sohbet edebilirsiniz.")
    
    check_api_keys()

    # Uygulama başlarken veritabanını session_state'e yükle (varsa)
    if st.session_state.vectorstore is None:
        st.session_state.vectorstore = load_or_create_db()

    # --- Sidebar (Veri Yükleme) ---
    with st.sidebar:
        st.header("📂 Döküman Yükle")
        uploaded_files = st.file_uploader("PDF veya Resim dosyası seçin", type=["pdf", "png", "jpg", "jpeg"], accept_multiple_files=True)
        
        if st.button("Yükle ve İşle"):
            if uploaded_files:
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                total_files = len(uploaded_files)
                new_files_processed = 0
                
                for i, uploaded_file in enumerate(uploaded_files):
                    file_name = uploaded_file.name
                    status_text.text(f"İşleniyor ({i+1}/{total_files}): {file_name} ...")
                    
                    if file_name in st.session_state.processed_files:
                        status_text.text(f"Atlanıyor (Zaten eklendi): {file_name}")
                        progress_bar.progress((i + 1) / total_files)
                        continue
                        
                    # Geçici bir dosyaya kaydet
                    file_extension = os.path.splitext(file_name)[1]
                    with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as temp_file:
                        temp_file.write(uploaded_file.getvalue())
                        temp_file_path = temp_file.name
                    
                    # Dosya Uzantısına Göre Çıkarım
                    try:
                        if uploaded_file.type == "application/pdf":
                            extracted_markdown = vision_extractor.extract_from_pdf(temp_file_path)
                        else:
                            extracted_markdown = vision_extractor.extract_from_image(temp_file_path)
                            
                        # Vektörel Veritabanına Yaz & Güncelle
                        if extracted_markdown:
                            status_text.text(f"Vektörleştiriliyor: {file_name} ...")
                            # vector_store.process_and_store içindeki model ile senkron gidiyor
                            new_vs = vector_store.process_and_store(extracted_markdown)
                            if new_vs:
                                st.session_state.vectorstore = new_vs
                                st.session_state.processed_files.add(file_name)
                                new_files_processed += 1
                            else:
                                st.error(f"Döküman vektörlere ayrılamadı: {file_name}")
                        else:
                            st.error(f"Dökümandan metin çıkarılamadı: {file_name}")
                    except Exception as e:
                         st.error(f"İşleme Hatası ({file_name}): {e}")
                    finally:
                        if 'temp_file_path' in locals():
                            try:
                                os.unlink(temp_file_path) # Temp dosyayı temizle
                            except Exception:
                                pass # Eğer dosya kilitli ise atla
                            
                    progress_bar.progress((i + 1) / total_files)
                
                status_text.text("Tüm işlemler tamamlandı!")
                if new_files_processed > 0:
                    st.success(f"{new_files_processed} yeni döküman başarıyla veritabanına eklendi!")
                    time.sleep(1)
                    st.rerun()
                else:
                    st.info("Eklenecek yeni döküman bulunamadı.")
            else:
                 st.warning("Lütfen işlem için bir dosya yükleyin!")

        st.divider()
        st.subheader("⚙️ Sistem Durumu")
        if st.session_state.vectorstore:
            st.success("🟢 Veritabanı Yüklü")
        else:
             st.warning("🟠 Veritabanı Boş")
             
        if st.button("🗑️ Sohbet Geçmişini Temizle"):
             st.session_state.messages = []
             st.session_state.msgs.clear()
             st.session_state.memory.clear()
             st.rerun()

    # --- Chat Interface ---
    st.subheader("💬 Asistan Sohbeti")
    
    # Mevcut mesajları çiz
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Kullanıcıdan Yeni Mesaj Alma
    if prompt_text := st.chat_input("Dökümanla ilgili aklınıza takılanları sorun..."):
        if not st.session_state.vectorstore:
            st.warning("Mesaj göndermeden önce lütfen soldan bir döküman yükleyerek veritabanı oluşturun.")
        else:
            # 1. Kullanıcı Mesajını Ekrana Ekle
            st.session_state.messages.append({"role": "user", "content": prompt_text})
            with st.chat_message("user"):
                st.markdown(prompt_text)

            # 2. RAG Chain Hazırlığı (Hafıza dahil)
            rag_chain = initialize_rag_chain(st.session_state.vectorstore)
            
            # Chat history'yi memory'den çek
            history = st.session_state.memory.load_memory_variables({}).get("history", [])

            # 3. Asistan Cevabı
            with st.chat_message("assistant"):
                message_placeholder = st.empty()
                with st.spinner("Düşünüyor..."):
                    try:
                        # RAG zincirini tetikle
                        response = rag_chain.invoke({
                            "input": prompt_text,
                            "history": history
                        })
                        
                        full_response = response.get("answer", "Üzgünüm, cevap üretilemedi.")
                        source_docs = response.get("context", [])
                        
                        # Cevabı parça parça yazdırma efekti (opsiyonel ama şık durur)
                        message_placeholder.markdown(full_response)
                        
                        # Kaynaklar Expandable olarak eklensin
                        if source_docs:
                            with st.expander("📚 Yararlanılan Kaynaklar"):
                                for i, doc in enumerate(source_docs):
                                    st.markdown(f"**Kaynak {i+1}:**")
                                    st.info(doc.page_content[:500] + ("..." if len(doc.page_content)>500 else ""))
                                    
                        # Hafızayı (Memory) güncelle
                        st.session_state.memory.save_context(
                            {"input": prompt_text}, 
                            {"output": full_response}
                        )

                    except Exception as e:
                        full_response = "Beklenmedik bir hata oluştu. " + str(e)
                        message_placeholder.error(full_response)

            st.session_state.messages.append({"role": "assistant", "content": full_response})

if __name__ == "__main__":
    main()
