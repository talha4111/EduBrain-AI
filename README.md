<div align="center">
  <h1>🧠 EduBrain-AI</h1>
  <p><strong>Görüntü İşleme (Vision) ve Vektör Veritabanı Destekli RAG (Retrieval-Augmented Generation) Chat Asistanı</strong></p>
  
  [![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)]()
  [![ChromaDB](https://img.shields.io/badge/Database-ChromaDB-FD5C44.svg)]()
  [![LLM](https://img.shields.io/badge/AI-LLM_RAG-7B1FA2.svg)]()
</div>

<br>

## 📖 Proje Hakkında
**EduBrain-AI**, eğitim dokümanlarını, PDF dosyalarını ve hatta görüntüleri (resim formatındaki belgeleri) analiz edip, içlerindeki bilgileri vektör veri tabanına (ChromaDB) kaydeden gelişmiş bir AI asistanıdır. Kullanıcılar sorular sorduğunda sistem yalnızca büyük dil modelini (LLM) kullanmakla kalmaz; doğrudan **Semantic Search (Anlamsal Arama)** yaparak yüklenmiş belgelerden en doğru kaynağı bulur ve cevabı üretir.

## ✨ Özellikler
- 👁️ **Görüntü İşleme (Vision Extractor):** Resim formatındaki (JPEG, PNG vs.) notların veya belgelerin okunup anlamlandırılması. Poppler altyapısını kullanarak PDF dönüştürmeleri gerçekleştirir.
- 🗄️ **Vektör Veritabanı (Vector Store):** Belge metinlerini anlamsal (embedding) olarak `ChromaDB` üzerinde saklayarak saniyeler içerisinde bağlam (context) arar.
- 💬 **Bağlamsal Chatbot (RAG):** Kullanıcının sorularına belgelere dayalı kesin ve referanslı cevaplar veren asistan.

## 🚀 Kurulum

1. **Repoyu İndirin:**
   ```bash
   git clone https://github.com/talha4111/EduBrain-AI.git
   cd EduBrain-AI
   ```

2. **Gereksinimleri Yükleyin:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ortam Değişkenleri:**
   Bir `.env` dosyası oluşturun ve gerekli API anahtarlarını (OpenAI vb.) tanımlayın:
   ```env
   OPENAI_API_KEY=your_key_here
   ```

4. **Çalıştırma:**
   ```bash
   python app.py
   ```

## 🧩 Modüller
- `app.py`: Ana web/API sunucusu.
- `vision_extractor.py`: Görsel veriyi ve PDF'leri OCR ve Vision modelleri ile analiz eder.
- `vector_store.py`: ChromaDB veritabanı CRUD operasyonları ve embedding yönetimini üstlenir.
- `chat_assistant.py`: RAG akışını koordine eden LangChain/LlamaIndex mantığı.

## 👨‍💻 Geliştirici
**Talha Gürler** - [@talha4111](https://github.com/talha4111)
