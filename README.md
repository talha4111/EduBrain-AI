<div align="center">
  <h1>🧠 EduBrain-AI</h1>
  <p><strong>Multimodal Görüntü İşleme (Gemini 2.0 Vision), Hibrit Metin Parçalama ve ChromaDB Vektör Veritabanı Destekli RAG Eğitim Asistanı</strong></p>
  
  [![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
  [![Streamlit](https://img.shields.io/badge/Streamlit-Web_UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
  [![LangChain](https://img.shields.io/badge/LangChain-RAG_Pipeline-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://www.langchain.com/)
  [![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-FD5C44?style=for-the-badge)](https://www.trychroma.com/)
  [![Gemini API](https://img.shields.io/badge/Google_Gemini-2.0_Flash_%26_Embeddings-8E75B2?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
</div>

<br>

## 📖 Proje Hakkında
**EduBrain-AI**, ders notlarını, akademik PDF dokümanlarını, el yazısı görselleri, tabloları ve diyagramları analiz ederek yapılandırılmış Markdown formatına dönüştüren ve **ChromaDB** vektör veritabanında indeksleyen uçtan uca bir **Multimodal RAG (Retrieval-Augmented Generation)** eğitim asistanıdır.

Kullanıcılar yükledikleri ders materyalleri hakkında soru sorduğunda sistem, **Anlamsal Arama (Semantic Search)** ile en alakalı belge parçalarını (`k=5`) getirir, konuşma geçmişini (`ConversationBufferMemory`) korur ve halüsinasyonu önleyen sıkı bağlam kurallarıyla kaynak referanslı yanıtlar üretir.

---

## ✨ Temel Özellikler & Mimari

- 👁️ **Multimodal Vision & OCR Çıkarımı (`vision_extractor.py`):**
  - `pdf2image` (Poppler) altyapısıyla çok sayfalı PDF belgelerini yüksek çözünürlüklü görsellere dönüştürür.
  - **Google Gemini 2.0 Flash Vision** modeli ile el yazısı ders notlarını, matematiksel ifadeleri, tabloları ve diyagramları hiyerarşik **Markdown** yapısına aktarır.
- 🧩 **İki Aşamalı Hibrit Parçalama (`vector_store.py`):**
  - **1. Aşama (`MarkdownHeaderTextSplitter`):** Çıkarılan metni `#`, `##`, `###` başlık hiyerarşisine göre anlamsal bölümlere ayırır ve üst veri (metadata) olarak korur.
  - **2. Aşama (`RecursiveCharacterTextSplitter`):** Uzun bölümleri `chunk_size=1000` ve `chunk_overlap=100` parametreleriyle bağlam kaybı olmadan alt parçalara böler.
- 🗄️ **Kalıcı Vektör Veritabanı (ChromaDB):**
  - Parçalanan metinleri `models/gemini-embedding-001` modeliyle vektör uzayına gömer (`GoogleGenerativeAIEmbeddings`) ve yerel `./chroma_db` dizininde kalıcı olarak saklar.
- 💬 **Hafızalı ve Kaynak Gösterimli RAG Arayüzü (`app.py` & `chat_assistant.py`):**
  - **Streamlit** tabanlı modern arayüz üzerinden çoklu PDF/görsel yükleme ve gerçek zamanlı indeksleme.
  - `StreamlitChatMessageHistory` ve LCEL (`RunnablePassthrough`, `StrOutputParser`) zinciri ile önceki soruları hatırlayan çok turlu (multi-turn) sohbet.
  - Her yanıtın altında hangi belge parçasından (`Header 1`, `Header 2`) bilgi çekildiğini gösteren şeffaf **Kaynak Referans** kutucukları.

---

## 🚀 Kurulum ve Çalıştırma

### 1. Repoyu Klonlayın
```bash
git clone https://github.com/talha4111/EduBrain-AI.git
cd EduBrain-AI
```

### 2. Bağımlılıkları Yükleyin
```bash
pip install -r requirements.txt
```

### 3. Ortam Değişkenlerini Tanımlayın (`.env`)
`.env.example` dosyasını `.env` olarak kopyalayın ve Google AI Studio'dan aldığınız Gemini API anahtarınızı ekleyin:
```bash
cp .env.example .env
```
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 4. Uygulamayı Başlatın
**Web Arayüzü (Streamlit):**
```bash
streamlit run app.py
```

**Komut Satırı (CLI) Asistanı:**
```bash
python chat_assistant.py
```

---

## 📂 Proje Dosya Yapısı
```text
EduBrain-AI/
├── app.py                # Streamlit web arayüzü, dosya yükleyici ve hafızalı LCEL RAG sohbet motoru
├── vision_extractor.py   # Gemini 2.0 Flash Vision ve Poppler tabanlı PDF/Görsel -> Markdown dönüştürücü
├── vector_store.py       # Hibrit Markdown/Recursive metin parçalayıcı ve ChromaDB vektör kayıt katmanı
├── chat_assistant.py     # Terminal tabanlı etkileşimli RAG soru-cevap asistanı
├── .env.example          # Örnek ortam değişkenleri şablonu
└── requirements.txt      # Python kütüphane bağımlılıkları
```

---

## 👨‍💻 Geliştirici
**Talha Gürler** — [GitHub (@talha4111)](https://github.com/talha4111)
