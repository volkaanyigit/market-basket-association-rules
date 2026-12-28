# Market Sepeti Verisinde Birliktelik Kurallarının Keşfi: Apriori ve FP-Growth Karşılaştırması
# Association Rule Mining on Market Basket Data: Apriori vs. FP-Growth

<p align="center">
  <a href="#-türkçe">🇹🇷 Türkçe</a> &nbsp;|&nbsp;
  <a href="#-english">🇬🇧 English</a>
</p>

---

## 🇹🇷 Türkçe

### Proje Hakkında
**Dokuz Eylül Üniversitesi – Yönetim Bilişim Sistemleri Bölümü** · **YBS4015 Yapay Zekâ Dönem Projesi**  
**Öğretim Üyesi:** Doç. Dr. Kutan Koruyan

Bu projede, Kaggle *Market Basket Optimisation* veri setindeki **7.501 müşteri sepeti** ve **119 benzersiz ürün** üzerinde denetimsiz öğrenme yöntemlerinden **birliktelik kuralları (association rules)** analizi gerçekleştirilmiştir. Çalışma kapsamında:
- **Apriori** ve **FP-Growth** algoritmaları 6 farklı destek eşiğinde doğruluk ve hız açısından karşılaştırılmış,
- Destek eşiği duyarlılık analizi (`%5,0 → %0,5`) ve popüler ürün yanlılığı (*maden suyu güven tuzağı*) incelenmiş,
- Bulunan kuralların genellenebilirliği **%70 eğitim / %30 test** ayrımıyla sınanmış,
- Sepete göre anlık tamamlayıcı ürün öneren **Streamlit web uygulaması** geliştirilmiştir.

### Temel Bulgular
| Ölçüt | Sonuç |
|---|---|
| Veri Seti | 7.501 sepet · 119 benzersiz ürün · Ort. 3,91 ürün/sepet |
| Sık Küme & Kurallar (`destek ≥ 0,005`, `güven ≥ 0,20`, `lift ≥ 1,20`) | 725 sık küme · **562 keşif kuralı** · **150 güvenilir ana kural** (`destek ≥ 0,01`) |
| En Güçlü Güvenilir Kural | `herb & pepper → ground beef` (120 sepet · Güven %32,3 · **Lift 3,29x**) |
| Güven Tuzağı Örneği | `eggs + ground beef → mineral water` (Güven %50,7 · Lift yalnızca 2,13x) |
| Apriori vs. FP-Growth | 6 eşikte **birebir aynı sık kümeler**; `0,001` eşiğinde FP-Growth **~3,8x daha hızlı** |
| %70 / %30 Kararlılık Testi | Testte **%92,5** `Lift > 1`, **%84,7** `Lift ≥ 1,20` · Ort. Lift: `1,90 → 1,72` |

### Proje Dosyaları
- `Market_Sepeti_Birliktelik_Analizi.ipynb` — Tüm analiz, grafikler, karşılaştırmalar ve çıktıların yer aldığı Jupyter Notebook
- `Market_Basket_Optimisation.csv` — 7.501 müşteri sepetini içeren veri seti
- `app.py` — 119 ürün için Türkçe etkileşimli Streamlit ürün öneri ve analiz arayüzü
- `baslat.bat` — Windows için tek tıkla web uygulamasını başlatma betiği
- `YBS4015_Market_Sepeti_Proje_Raporu_Guncel.pdf` — DEÜ YBS yazım kılavuzuna uygun proje raporu
- `requirements.txt` — Gerekli Python kütüphaneleri

### Kurulum ve Çalıştırma
```bash
# 1. Bağımlılıkları kurun
pip install -r requirements.txt

# 2. Etkileşimli web uygulamasını başlatın
streamlit run app.py
```
Alternatif olarak `Market_Sepeti_Birliktelik_Analizi.ipynb` dosyasını doğrudan **Jupyter Notebook** veya **Google Colab** üzerinde çalıştırabilirsiniz.

### Proje Ekibi
- Volkan Yiğit
- Gani Özdemir
- Sinan Sukan
- İsmail Saba

---

## 🇬🇧 English

### About the Project
**Dokuz Eylül University – Department of Management Information Systems** · **YBS4015 Artificial Intelligence Term Project**  
**Instructor:** Assoc. Prof. Dr. Kutan Koruyan

This project applies unsupervised **association rule mining** to the Kaggle *Market Basket Optimisation* dataset (**7,501 customer transactions** and **119 unique products**). Key components of the study include:
- Comparing **Apriori** and **FP-Growth** across 6 support thresholds for exact result equivalence and runtime scalability,
- Conducting support-threshold sensitivity analysis (`5.0% → 0.5%`) and illustrating popularity bias (*the mineral water confidence trap*),
- Validating rule stability on unseen transactions via a **70% train / 30% test** split,
- Building an interactive **Streamlit web application** for real-time market basket product recommendations.

### Key Results
| Metric | Result |
|---|---|
| Dataset | 7,501 baskets · 119 unique items · Avg. 3.91 items/basket |
| Itemsets & Rules (`support ≥ 0.005`, `confidence ≥ 0.20`, `lift ≥ 1.20`) | 725 frequent itemsets · **562 exploratory rules** · **150 core rules** (`support ≥ 0.01`) |
| Strongest Core Rule | `herb & pepper → ground beef` (120 baskets · Conf. 32.3% · **Lift 3.29x**) |
| Confidence Trap Example | `eggs + ground beef → mineral water` (Conf. 50.7% · Lift only 2.13x) |
| Apriori vs. FP-Growth | **Identical itemsets** across all 6 thresholds; FP-Growth is **~3.8x faster** at `0.001` |
| 70/30 Stability Test | **92.5%** retained `Lift > 1`, **84.7%** retained `Lift ≥ 1.20` · Mean Lift: `1.90 → 1.72` |

### Repository Structure
- `Market_Sepeti_Birliktelik_Analizi.ipynb` — Complete Jupyter Notebook with code, outputs, and visualizations
- `Market_Basket_Optimisation.csv` — Transaction dataset (7,501 baskets)
- `app.py` — Interactive Streamlit web app for live basket recommendations and algorithm comparison
- `baslat.bat` — One-click Windows launcher for the Streamlit app
- `YBS4015_Market_Sepeti_Proje_Raporu_Guncel.pdf` — Academic project report (Turkish)
- `requirements.txt` — Python dependencies

### Installation & Usage
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the interactive Streamlit web app
streamlit run app.py
```
Alternatively, open `Market_Sepeti_Birliktelik_Analizi.ipynb` directly in **Jupyter Notebook** or **Google Colab**.

### Team
- Volkan Yiğit
- Gani Özdemir
- Sinan Sukan
- İsmail Saba
