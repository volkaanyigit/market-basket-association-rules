import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Market Sepeti Ürün Öneri Sistemi",
    page_icon="🛒",
    layout="centered",
)

CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Market_Basket_Optimisation.csv")

# Veri setindeki 119 ürünün tamamı için Türkçe karşılıklar
TR_AD = {
    "almonds": "badem",
    "antioxydant juice": "antioksidan meyve suyu",
    "asparagus": "kuşkonmaz",
    "avocado": "avokado",
    "babies food": "bebek maması",
    "bacon": "pastırma / füme et",
    "barbecue sauce": "barbekü sosu",
    "black tea": "siyah çay",
    "blueberries": "yaban mersini",
    "body spray": "vücut spreyi",
    "bramble": "böğürtlen",
    "brownies": "browni",
    "bug spray": "böcek spreyi",
    "burger sauce": "burger sosu",
    "burgers": "burger",
    "butter": "tereyağı",
    "cake": "kek",
    "candy bars": "çikolata bar",
    "carrots": "havuç",
    "cauliflower": "karnabahar",
    "cereals": "kahvaltılık gevrek",
    "champagne": "şampanya",
    "chicken": "tavuk",
    "chili": "acı biber",
    "chocolate": "çikolata",
    "chocolate bread": "çikolatalı ekmek",
    "chutney": "hint sosu (chutney)",
    "cider": "elma şırası",
    "clothes accessories": "giyim aksesuarı",
    "cookies": "kurabiye",
    "cooking oil": "yemeklik yağ",
    "corn": "mısır",
    "cottage cheese": "lor peyniri",
    "cream": "krema",
    "dessert wine": "tatlı şarap",
    "eggplant": "patlıcan",
    "eggs": "yumurta",
    "energy bar": "enerji barı",
    "energy drink": "enerji içeceği",
    "escalope": "ince dilimlenmiş et (eskalop)",
    "extra dark chocolate": "ekstra bitter çikolata",
    "flax seed": "keten tohumu",
    "french fries": "patates kızartması",
    "french wine": "fransız şarabı",
    "fresh bread": "taze ekmek",
    "fresh tuna": "taze ton balığı",
    "fromage blanc": "taze beyaz peynir",
    "frozen smoothie": "dondurulmuş smoothie",
    "frozen vegetables": "donuk sebze",
    "gluten free bar": "glutensiz bar",
    "grated cheese": "rendelenmiş peynir",
    "green beans": "taze fasulye",
    "green grapes": "yeşil üzüm",
    "green tea": "yeşil çay",
    "ground beef": "kıyma",
    "gums": "sakız",
    "ham": "jambon",
    "hand protein bar": "protein bar (el boy)",
    "herb & pepper": "baharat karışımı",
    "honey": "bal",
    "hot dogs": "sosisli",
    "ketchup": "ketçap",
    "light cream": "hafif krema",
    "light mayo": "hafif mayonez",
    "low fat yogurt": "az yağlı yoğurt",
    "magazines": "dergi",
    "mashed potato": "patates püresi",
    "mayonnaise": "mayonez",
    "meatballs": "köfte",
    "melons": "kavun",
    "milk": "süt",
    "mineral water": "maden suyu",
    "mint": "nane",
    "mint green tea": "naneli yeşil çay",
    "muffins": "muffin kek",
    "mushroom cream sauce": "mantarlı krema sosu",
    "napkins": "peçete",
    "nonfat milk": "yağsız süt",
    "oatmeal": "yulaf ezmesi",
    "oil": "sıvı yağ",
    "olive oil": "zeytinyağı",
    "pancakes": "pankek",
    "parmesan cheese": "parmesan peyniri",
    "pasta": "makarna",
    "pepper": "karabiber",
    "pet food": "evcil hayvan maması",
    "pickles": "turşu",
    "protein bar": "protein bar",
    "red wine": "kırmızı şarap",
    "rice": "pirinç",
    "salad": "salata",
    "salmon": "somon",
    "salt": "tuz",
    "sandwich": "sandviç",
    "shallot": "arpacık soğan",
    "shampoo": "şampuan",
    "shrimp": "karides",
    "soda": "soda / gazoz",
    "soup": "çorba",
    "spaghetti": "spagetti",
    "sparkling water": "sodalı su",
    "spinach": "ıspanak",
    "strawberries": "çilek",
    "strong cheese": "eski kaşar / sert peynir",
    "tea": "çay",
    "tomato juice": "domates suyu",
    "tomato sauce": "domates sosu",
    "tomatoes": "domates",
    "toothpaste": "diş macunu",
    "turkey": "hindi",
    "vegetables mix": "karışık sebze",
    "water spray": "su spreyi",
    "white wine": "beyaz şarap",
    "whole weat flour": "tam buğday unu",
    "whole wheat pasta": "tam buğday makarna",
    "whole wheat rice": "tam buğday pirinç",
    "yams": "tatlı patates",
    "yogurt cake": "yoğurtlu kek",
    "zucchini": "kabak",
}


def tr_goster(urun: str) -> str:
    tr = TR_AD.get(urun, urun)
    return f"{tr} ({urun})"


def tr_kume(urunler) -> str:
    return " + ".join(TR_AD.get(u, u) for u in sorted(urunler))


def bag_rozeti(lift: float) -> str:
    if lift >= 2.5:
        return "🟢 Çok Güçlü Bağ"
    if lift >= 1.8:
        return "🔵 Güçlü Bağ"
    return "🟡 Orta Düzey Bağ"


@st.cache_data(show_spinner="Sepet verisi ve kurallar hazırlanıyor...")
def veriyi_ve_kurallari_hazirla(csv_path: str):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            "Market_Basket_Optimisation.csv dosyası bulunamadı. "
            "Dosyanın app.py ile aynı klasörde olduğundan emin olun."
        )

    ham = pd.read_csv(csv_path, header=None, names=range(20))
    sepetler = [
        sorted({str(u).strip() for u in satir.dropna() if str(u).strip()})
        for _, satir in ham.iterrows()
    ]
    n_sepet = len(sepetler)
    boyut = pd.Series([len(s) for s in sepetler])
    sayim = pd.Series([u for s in sepetler for u in s]).value_counts()

    te = TransactionEncoder()
    df = pd.DataFrame(te.fit(sepetler).transform(sepetler), columns=te.columns_)

    # Sabit proje eşikleri: min_support=0.005, min_confidence=0.20, min_lift=1.20
    sik = fpgrowth(df, min_support=0.005, use_colnames=True)
    kurallar = association_rules(sik, metric="confidence", min_threshold=0.20)
    kurallar = kurallar[kurallar["lift"] >= 1.20].copy()
    kurallar["sepet_sayisi"] = (kurallar["support"] * n_sepet).round().astype(int)
    kurallar["oncul_tr"] = kurallar["antecedents"].apply(tr_kume)
    kurallar["sonuc_tr"] = kurallar["consequents"].apply(tr_kume)

    # %70 / %30 Kararlılık testi (seed=42)
    rng = np.random.default_rng(42)
    idx = rng.permutation(n_sepet)
    kes = int(0.7 * n_sepet)
    egitim, test = df.iloc[idx[:kes]], df.iloc[idx[kes:]]
    s_e = fpgrowth(egitim, min_support=0.005, use_colnames=True)
    k_e = association_rules(s_e, metric="confidence", min_threshold=0.20)
    k_e = k_e[k_e["lift"] >= 1.20].copy()

    def test_lift(a, c):
        A = test[list(a)].all(axis=1)
        C = test[list(c)].all(axis=1)
        pc = C.mean()
        conf = (A & C).sum() / A.sum() if A.sum() else np.nan
        return conf / pc if pc > 0 else np.nan

    k_e["lift_test"] = [test_lift(a, c) for a, c in zip(k_e["antecedents"], k_e["consequents"])]

    return df, n_sepet, boyut, sayim, sik, kurallar, k_e


def urun_oner(kurallar: pd.DataFrame, secili_urunler: list[str], adet: int = 5):
    if not secili_urunler:
        return pd.DataFrame(), 0
    sepet = {u.strip().lower() for u in secili_urunler}
    maske = [
        a <= sepet and c.isdisjoint(sepet)
        for a, c in zip(kurallar["antecedents"], kurallar["consequents"])
    ]
    uygun = kurallar[maske].sort_values(["lift", "confidence"], ascending=False)
    toplam_eslesen = len(uygun)
    if uygun.empty:
        return pd.DataFrame(), 0
    return uygun.drop_duplicates("sonuc_tr").head(adet).reset_index(drop=True), toplam_eslesen


def esik_alti_birliktelik(df: pd.DataFrame, secili_urunler: list[str], haric_urunler: set[str], adet: int = 3):
    if not secili_urunler:
        return pd.DataFrame()
    sepet_maske = df[secili_urunler].all(axis=1)
    sepet_adet = int(sepet_maske.sum())
    if sepet_adet == 0:
        return pd.DataFrame()

    n_toplam = len(df)
    alt = df[sepet_maske]
    satirlar = []
    for col in df.columns:
        if col in secili_urunler or col in haric_urunler:
            continue
        birlikte = int(alt[col].sum())
        if birlikte == 0:
            continue
        conf = birlikte / sepet_adet
        sup_b = df[col].mean()
        lift = conf / sup_b if sup_b > 0 else 0
        satirlar.append({
            "urun": TR_AD.get(col, col),
            "birlikte_sepet": birlikte,
            "destek": birlikte / n_toplam,
            "guven": conf,
            "lift": lift,
        })
    if not satirlar:
        return pd.DataFrame()
    res = pd.DataFrame(satirlar).sort_values(["birlikte_sepet", "lift"], ascending=False)
    return res.head(adet).reset_index(drop=True)


# --- Başlat ---
try:
    df, N, boyut, sayim, sik, kurallar, k_e = veriyi_ve_kurallari_hazirla(CSV_PATH)
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

guvenilir = kurallar[kurallar["support"] >= 0.01].copy()
tum_urunler = sorted(df.columns.tolist(), key=lambda u: TR_AD.get(u, u))

# --- Üst Başlık ---
st.title("🛒 Market Sepeti Analizi")
st.caption("YBS4015 Yapay Zekâ Dönem Projesi · 7.501 müşteri sepetinden Apriori & FP-Growth ile birliktelik keşfi")

# --- 3 Temiz Sekme ---
tab1, tab2, tab3 = st.tabs([
    "🛍️ Ürün Önerisi Dene",
    "📊 Bulgular ve Grafikler",
    "⚡ Algoritma & %70/%30 Testi",
])

# ==================== SEKME 1: ÜRÜN ÖNERİSİ ====================
with tab1:
    st.subheader("Sepette hangi ürünler var?")
    st.write("Hazır sepetlerden birini seçin ya da 119 ürün arasından arama yaparak ekleyin; sistem en güçlü tamamlayıcı ürünleri detaylı metrikleriyle önersin.")

    if "sepet" not in st.session_state:
        st.session_state.sepet = ["spaghetti", "mineral water"]

    c1, c2, c3, c4 = st.columns(4)
    if c1.button("🍝 Spagetti + Su", use_container_width=True):
        st.session_state.sepet = ["spaghetti", "mineral water"]
    if c2.button("🌿 Baharat", use_container_width=True):
        st.session_state.sepet = ["herb & pepper"]
    if c3.button("🥩 Yumurta + Kıyma", use_container_width=True):
        st.session_state.sepet = ["eggs", "ground beef"]
    if c4.button("🍪 Kurabiye", use_container_width=True):
        st.session_state.sepet = ["cookies"]

    secilenler = st.multiselect(
        "Sepetinizdeki ürünler (119 ürün):",
        options=tum_urunler,
        format_func=tr_goster,
        key="sepet",
        placeholder="Ürün seçin veya yazarak arayın...",
    )

    st.divider()

    if not secilenler:
        st.info("Öneri görmek için yukarıdan en az 1 ürün seçin.")
    else:
        sepet_gecis = int(df[secilenler].all(axis=1).sum())
        sepet_oran = sepet_gecis / N * 100
        oneriler, toplam_eslesen = urun_oner(kurallar, secilenler, adet=5)
        en_yuksek_lift = f"{oneriler['lift'].max():.2f}x" if not oneriler.empty else "—"

        # Sepet özet şeridi
        s1, s2, s3 = st.columns(3)
        s1.metric("Bu Sepetin Verideki Sıklığı", f"{sepet_gecis} sepet", f"%{sepet_oran:.2f} oran")
        s2.metric("Eşleşen Güçlü Kural", f"{toplam_eslesen} kural")
        s3.metric("En Yüksek Lift", en_yuksek_lift)

        onerilen_set = set()
        if oneriler.empty:
            st.warning(
                "Bu sepet için proje eşiklerini (destek ≥ %0,5 · güven ≥ %20 · lift ≥ 1,2) geçen "
                "güçlü bir birliktelik kuralı bulunamadı. Sistem zayıf/tesadüfi ürünlerde öneri üretmez."
            )
        else:
            st.success(f"Sepetinize en uygun **{len(oneriler)}** güçlü ürün önerisi:")
            for idx, row in oneriler.iterrows():
                onerilen_set.update(row["consequents"])
                guven_yuzde = row["confidence"] * 100
                lift_kat = row["lift"]
                destek_yuzde = row["support"] * 100
                with st.container(border=True):
                    h_col1, h_col2 = st.columns([3, 1])
                    h_col1.markdown(f"### {idx + 1}. 🎯 {row['sonuc_tr'].title()}")
                    h_col2.markdown(f"**{bag_rozeti(lift_kat)}**")

                    st.write(
                        f"**{row['oncul_tr']}** alan müşterilerin **%{guven_yuzde:.1f}'i** bunu da alıyor — "
                        f"tesadüfe göre **{lift_kat:.2f} kat** daha olası!"
                    )

                    mc1, mc2, mc3 = st.columns(3)
                    mc1.metric("Lift (Bağ Gücü)", f"{lift_kat:.2f}x")
                    mc2.metric("Güven (Confidence)", f"%{guven_yuzde:.1f}")
                    mc3.metric("Destek (Support)", f"%{destek_yuzde:.2f}", f"{row['sepet_sayisi']} sepet")

                    st.progress(min(float(row["confidence"]), 1.0), text=f"Birlikte alınma oranı (Güven): %{guven_yuzde:.1f}")
                    st.caption(f"Tetikleyen kural: {row['oncul_tr']} → {row['sonuc_tr']}")

        if len(oneriler) < 3:
            alt_df = esik_alti_birliktelik(df, secilenler, onerilen_set, adet=3)
            if not alt_df.empty:
                with st.expander("ℹ️ Eşik altında kalan diğer gerçek birlikte alımlar (bilgi amaçlı)"):
                    st.caption(
                        "Aşağıdaki ürünler veri setinde bu sepetle birlikte görülmüştür ancak "
                        "proje barajlarını (destek ≥ %0,5, güven ≥ %20, lift ≥ 1,2) geçmediği için ana öneri sayılmaz:"
                    )
                    g = alt_df.copy()
                    g["destek"] = (g["destek"] * 100).round(2).astype(str) + "%"
                    g["guven"] = (g["guven"] * 100).round(1).astype(str) + "%"
                    g["lift"] = g["lift"].round(2).astype(str) + "x"
                    g.columns = ["Ürün", "Birlikte Sepet", "Destek", "Güven", "Lift"]
                    st.dataframe(g, use_container_width=True, hide_index=True)

# ==================== SEKME 2: BULGULAR VE GRAFİKLER ====================
with tab2:
    st.subheader("Veri Seti ve Kural Özeti")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Toplam Sepet", "7.501", "Ort. 3,91 ürün")
    m2.metric("Farklı Ürün", "119", "En sık: maden suyu")
    m3.metric("Keşif Kuralı", f"{len(kurallar)}", "≥ 38 sepet (%0,5)")
    m4.metric("Ana Kural", f"{len(guvenilir)}", "≥ 76 sepet (%1,0)")

    st.divider()
    liste_tipi = st.radio(
        "Hangi kural listesini incelemek istersiniz?",
        ["Ana Liste (en az 76 sepet — daha güvenilir)", "Keşif Havuzu (en az 38 sepet — sürpriz kurallar dahil)"],
        horizontal=True,
    )
    aktif = guvenilir if "Ana Liste" in liste_tipi else kurallar
    en_iyi_8 = aktif.sort_values("lift", ascending=False).head(8)

    fig, ax = plt.subplots(figsize=(8, 4))
    etiketler = [f"{r['oncul_tr']} → {r['sonuc_tr']}" for _, r in en_iyi_8.iterrows()][::-1]
    degerler = en_iyi_8["lift"].values[::-1]
    bars = ax.barh(etiketler, degerler, color="#16A085", height=0.65)
    for bar, val in zip(bars, degerler):
        ax.text(val + 0.05, bar.get_y() + bar.get_height() / 2, f"{val:.2f}x", va="center", fontsize=9, fontweight="bold")
    ax.set_xlim(0, max(degerler) * 1.18)
    ax.set_xlabel("Tesadüfe göre kaç kat fazla birlikte alınıyor? (Lift)")
    ax.set_title("Lift'e Göre En Güçlü 8 Birliktelik")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    tablo = en_iyi_8[["oncul_tr", "sonuc_tr", "sepet_sayisi", "support", "confidence", "lift"]].copy()
    tablo["support"] = (tablo["support"] * 100).round(2).astype(str) + "%"
    tablo["confidence"] = (tablo["confidence"] * 100).round(1).astype(str) + "%"
    tablo["lift"] = tablo["lift"].round(2).astype(str) + "x"
    tablo.columns = ["Sepetteki Ürün", "Birlikte Alınan", "Sepet Sayısı", "Destek", "Güven", "Lift"]
    st.dataframe(tablo, use_container_width=True, hide_index=True)

    st.info(
        "💡 **Güven Tuzağı Notu:** Maden suyu tek başına sepetlerin **%23,8'inde** (1.788 sepet) bulunur. "
        "Bu yüzden `yumurta + kıyma → maden suyu` kuralında güven **%50,7** çıksa da lift yalnızca **2,13x**'tir. "
        "Oysa `baharat karışımı → kıyma` kuralı **%32,3** güvenle **3,29x** lift üretir — gerçek mutfak bağı buradadır."
    )

    with st.expander("📈 Veri Keşfi: Sepet Boyutu ve En Sık 15 Ürün"):
        fig_eda, ax_eda = plt.subplots(1, 2, figsize=(10.5, 3.8))
        boyut.value_counts().sort_index().plot.bar(ax=ax_eda[0], color="#2B5B84", width=0.75)
        ax_eda[0].set_title("Sepet Boyutu Dağılımı")
        ax_eda[0].set_xlabel("Sepetteki Ürün Sayısı")
        ax_eda[0].set_ylabel("Sepet Sayısı")
        ax_eda[0].spines[["top", "right"]].set_visible(False)

        top15 = sayim.head(15)[::-1] / N * 100
        top15.index = [TR_AD.get(u, u) for u in top15.index]
        top15.plot.barh(ax=ax_eda[1], color="#E67E22", width=0.72)
        ax_eda[1].set_title("En Sık Alınan 15 Ürün")
        ax_eda[1].set_xlabel("Sepetlerde Bulunma Oranı (%)")
        ax_eda[1].spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig_eda)
        plt.close(fig_eda)

    with st.expander("🎨 562 Kuralın Destek – Güven – Lift Dağılım Grafiği"):
        fig_sc, ax_sc = plt.subplots(figsize=(7.5, 4.3))
        sc = ax_sc.scatter(
            kurallar["support"] * 100,
            kurallar["confidence"] * 100,
            c=kurallar["lift"],
            cmap="viridis",
            s=22,
            alpha=0.78,
        )
        ax_sc.axvline(1.0, color="#E67E22", ls="--", lw=1.2, label="Ana liste sınırı (%1,0)")
        ax_sc.set_xlabel("Destek (%) — tüm sepetlerin yüzde kaçında var?")
        ax_sc.set_ylabel("Güven (%) — öncülü alanın sonucu alma oranı")
        ax_sc.set_title("562 Kuralın Dağılımı (Renk = Lift)")
        plt.colorbar(sc, ax=ax_sc, label="Lift (bağ gücü)")
        ax_sc.legend(loc="upper right")
        ax_sc.grid(alpha=0.25)
        ax_sc.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig_sc)
        plt.close(fig_sc)

# ==================== SEKME 3: ALGORİTMA & %70/%30 TESTİ ====================
with tab3:
    st.subheader("Apriori ve FP-Growth Canlı Karşılaştırma")
    st.write(
        "İki algoritma da **birebir aynı 725 sık ürün kümesini** bulur. "
        "Aşağıdan proje eşiğinde anlık karşılaştırma yapabilir veya 6 farklı eşikte hız grafiğini çalıştırabilirsiniz."
    )

    b1, b2 = st.columns(2)
    hizli_test = b1.button("▶️ Hızlı Karşılaştırma (Eşik: %0,5)", type="primary", use_container_width=True)
    detay_test = b2.button("📊 6 Eşikte Detaylı Hız Testi", use_container_width=True)

    if hizli_test:
        t0 = time.perf_counter()
        ap = apriori(df, min_support=0.005, use_colnames=True)
        t_ap = time.perf_counter() - t0

        t0 = time.perf_counter()
        fp = fpgrowth(df, min_support=0.005, use_colnames=True)
        t_fp = time.perf_counter() - t0

        ayni = (
            {(frozenset(i), round(s, 6)) for s, i in zip(ap["support"], ap["itemsets"])}
            == {(frozenset(i), round(s, 6)) for s, i in zip(fp["support"], fp["itemsets"])}
        )

        k1, k2 = st.columns(2)
        with k1:
            with st.container(border=True):
                st.markdown("#### Apriori")
                st.metric("Bulunan Sık Küme", f"{len(ap)}")
                st.metric("Çalışma Süresi", f"{t_ap:.3f} sn")
                st.caption("Seviye seviye aday üretir; her turda veriyi tarar.")
        with k2:
            with st.container(border=True):
                st.markdown("#### FP-Growth")
                st.metric("Bulunan Sık Küme", f"{len(fp)}")
                st.metric("Çalışma Süresi", f"{t_fp:.3f} sn")
                st.caption("Veriyi 2 taramada FP-Tree ağacına sıkıştırır.")

        if ayni:
            st.success("✅ İki algoritma da **birebir aynı 725 sık ürün kümesini** buldu!")

    if detay_test:
        with st.spinner("6 farklı destek eşiğinde Apriori ve FP-Growth ölçülüyor..."):
            satirlar = []
            for ms in [0.02, 0.01, 0.005, 0.003, 0.002, 0.001]:
                t0 = time.perf_counter(); ap = apriori(df, min_support=ms, use_colnames=True); t_ap = time.perf_counter() - t0
                t0 = time.perf_counter(); fp = fpgrowth(df, min_support=ms, use_colnames=True); t_fp = time.perf_counter() - t0
                ayni = (
                    {(frozenset(i), round(s, 6)) for s, i in zip(ap["support"], ap["itemsets"])}
                    == {(frozenset(i), round(s, 6)) for s, i in zip(fp["support"], fp["itemsets"])}
                )
                satirlar.append({
                    "Destek Eşiği": f"%{ms*100:.1f}",
                    "ms": ms,
                    "Sık Küme": len(ap),
                    "Apriori (sn)": round(t_ap, 3),
                    "FP-Growth (sn)": round(t_fp, 3),
                    "Hız Oranı": f"{(t_ap / t_fp):.1f}x" if t_fp > 0 else "—",
                    "Aynı Sonuç": "✅ Evet" if ayni else "❌ Hayır",
                })
            kdf = pd.DataFrame(satirlar)
            st.session_state.detay_kdf = kdf

    if "detay_kdf" in st.session_state:
        kdf = st.session_state.detay_kdf
        st.dataframe(kdf.drop(columns=["ms"]), use_container_width=True, hide_index=True)

        fig_cmp, ax_cmp = plt.subplots(figsize=(7.5, 3.8))
        ax_cmp.plot(kdf["ms"], kdf["Apriori (sn)"], marker="o", lw=2.2, color="#2B5B84", label="Apriori")
        ax_cmp.plot(kdf["ms"], kdf["FP-Growth (sn)"], marker="s", lw=2.2, color="#E67E22", label="FP-Growth")
        ax_cmp.set_xscale("log")
        ax_cmp.invert_xaxis()
        ax_cmp.set_xlabel("min_support (log ölçek, sağa doğru düşer)")
        ax_cmp.set_ylabel("Süre (saniye)")
        ax_cmp.set_title("Destek Eşiği Düştükçe Apriori vs. FP-Growth Süresi")
        ax_cmp.legend()
        ax_cmp.grid(alpha=0.28)
        ax_cmp.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig_cmp)
        plt.close(fig_cmp)

    st.divider()
    st.subheader("%70 Eğitim / %30 Test Kararlılık Sonucu")
    st.write("Kurallar 7.501 sepetin %70'inde (5.250 sepet) çıkarılıp hiç görülmemiş %30'unda (2.251 sepet) test edildi:")

    oran1 = 100 * (k_e["lift_test"] > 1).mean()
    oran12 = 100 * (k_e["lift_test"] >= 1.20).mean()
    ort_eg = k_e["lift"].mean()
    ort_te = k_e["lift_test"].mean()

    t1, t2, t3 = st.columns(3)
    t1.metric("Yeni Sepetlerde Süren", f"%{oran1:.1f}", "Testte Lift > 1")
    t2.metric("Güçlü Kalan", f"%{oran12:.1f}", "Testte Lift ≥ 1,20")
    t3.metric("Ortalama Lift", f"{ort_eg:.2f} → {ort_te:.2f}", "Eğitim → Test")

    fig_st, ax_st = plt.subplots(figsize=(6.8, 4.2))
    ax_st.scatter(k_e["lift"], k_e["lift_test"], s=16, alpha=0.6, color="#2B5B84")
    m = float(max(k_e["lift"].max(), k_e["lift_test"].dropna().max()))
    ax_st.plot([1, m], [1, m], color="#E67E22", ls="--", lw=1.3, label="Eğitim = Test")
    ax_st.axhline(1, color="#64748B", lw=0.8, ls=":")
    ax_st.set_xlabel("Lift (Eğitim, %70)")
    ax_st.set_ylabel("Lift (Test, %30)")
    ax_st.set_title("Kurallar Hiç Görülmemiş Test Sepetlerinde de Geçerli mi?")
    ax_st.legend()
    ax_st.grid(alpha=0.25)
    ax_st.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig_st)
    plt.close(fig_st)
