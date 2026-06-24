import re
import pandas as pd
import streamlit as st
from docx import Document
from sentence_transformers import SentenceTransformer, util
from io import BytesIO

# ── Sayfa ayarları ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TİS Madde Eşleştirme",
    page_icon="📄",
    layout="wide"
)

st.title("📄 TİS Madde Eşleştirme Sistemi")
st.caption("Word dosyasını yükleyin → sistem maddelerini otomatik eşleştirin")

# ── Model (bir kez yükle, cache'le) ──────────────────────────────────────────
@st.cache_resource
def model_yukle():
    return SentenceTransformer('intfloat/multilingual-e5-small')

with st.spinner("Model yükleniyor, lütfen bekleyin..."):
    model = model_yukle()

# ── Sistem maddeleri tanımları ────────────────────────────────────────────────
SISTEM_MADDELERI_TANIM = {
    "Ücret Zammı":        {"anahtarlar": ["ücret zammı", "taban ücret", "ücret artış", "zam oranı"]},
    "Yevmiye":            {"anahtarlar": ["yevmiye", "günlük ücret", "taban ücret"]},
    "Kıdem Zammı":        {"anahtarlar": ["kıdem zammı"]},
    "Çocuk Yardımı":      {"anahtarlar": ["çocuk yardımı"]},
    "Aile Yardımı":       {"anahtarlar": ["aile yardımı"]},
    "Yemek Yardımı":      {"anahtarlar": ["yemek yardımı", "yemek ücreti"]},
    "Yakacak Yardımı":    {"anahtarlar": ["yakacak yardımı", "yakıt yardımı", "kömür yardımı"]},
    "Sorumluluk Primi":   {"anahtarlar": ["sorumluluk primi", "iş riski primi", "direksiyon primi"]},
    "Ulaşım Yardımı":     {"anahtarlar": ["ulaşım yardımı", "yol yardımı", "servis yardımı"]},
    "Öğrenim Yardımı":    {"anahtarlar": ["öğrenim yardımı", "eğitim yardımı", "okul yardımı"]},
    "İkramiye":           {"anahtarlar": ["ikramiye"]},
    "İlave Tediye":       {"anahtarlar": ["ilave tediye"]},
    "Bayram Yardımı":     {"anahtarlar": ["bayram yardımı", "bayram harçlığı", "ramazan yardımı"]},
    "Giyim Yardımı":      {"anahtarlar": ["giyim yardımı", "giyecek yardımı", "elbise yardımı"]},
    "Evlenme Yardımı":    {"anahtarlar": ["evlenme yardımı", "evlilik yardımı", "nikah yardımı"]},
    "Doğum Yardımı":      {"anahtarlar": ["doğum yardımı"]},
    "Doğal Afet Yardımı": {"anahtarlar": ["doğal afet", "tabii afet", "afet yardımı"]},
    "Ölüm Yardımı":       {"anahtarlar": ["ölüm yardımı", "vefat yardımı"]},
    "Fazla Çalışma":      {"anahtarlar": ["fazla çalışma", "fazla mesai", "fazla sürelerle çalışma"]},
    "Hafta Tatili":       {"anahtarlar": ["hafta tatili", "tatillerde çalışma"]},
    "UGBT":               {"anahtarlar": ["ulusal bayram", "genel tatil", "milli bayram", "tatil günleri çalışma"]},
    "Gece Çalışması":     {"anahtarlar": ["gece çalışması", "gece mesaisi", "gece vardiyası"]},
    "Çalışma Süresi":     {"anahtarlar": ["çalışma süresi", "normal çalışma süresi", "haftalık çalışma"]},
    "Kıdem Tazminatı":    {"anahtarlar": ["kıdem tazminatı"]},
    "Yıllık İzin":        {"anahtarlar": ["yıllık izin", "yıllık ücretli izin"]},
}

# ── Fonksiyonlar ──────────────────────────────────────────────────────────────
def tis_maddelerini_oku(dosya):
    doc = Document(dosya)
    maddeler = []
    mevcut_baslik = None
    mevcut_icerik = []

    for para in doc.paragraphs:
        metin = para.text.strip()
        if not metin:
            continue
        if re.match(r'(?i)madde[\s\-:]*\d+', metin):
            if mevcut_baslik:
                maddeler.append({
                    'baslik': mevcut_baslik,
                    'icerik': ' '.join(mevcut_icerik)
                })
            mevcut_baslik = metin
            mevcut_icerik = []
        elif mevcut_baslik:
            mevcut_icerik.append(metin)

    if mevcut_baslik:
        maddeler.append({
            'baslik': mevcut_baslik,
            'icerik': ' '.join(mevcut_icerik)
        })
    return maddeler


def en_iyi_eslestir(sistem_maddesi, tis_maddeleri_listesi):
    tanim = SISTEM_MADDELERI_TANIM[sistem_maddesi]
    anahtarlar = tanim["anahtarlar"]

    # Aşama 1: Başlıkta birebir ara
    baslik_eslesmeler = []
    for m in tis_maddeleri_listesi:
        baslik_lower = m['baslik'].lower()
        for anahtar in anahtarlar:
            if anahtar.lower() in baslik_lower:
                baslik_eslesmeler.append(m)
                break

    if len(baslik_eslesmeler) == 1:
        return baslik_eslesmeler[0], 1.0, "başlık"

    if len(baslik_eslesmeler) > 1:
        sorgu_vektor = model.encode(f"query: {sistem_maddesi}", convert_to_tensor=True)
        en_iyi_skor, en_iyi_madde = 0, None
        for m in baslik_eslesmeler:
            vektor = model.encode(f"query: {m['baslik']}", convert_to_tensor=True)
            skor = util.cos_sim(sorgu_vektor, vektor).item()
            if skor > en_iyi_skor:
                en_iyi_skor, en_iyi_madde = skor, m
        return en_iyi_madde, round(en_iyi_skor, 3), "başlık"

    # Aşama 2: İçerikte ara
    icerik_eslesmeler = []
    for m in tis_maddeleri_listesi:
        icerik_lower = m['icerik'].lower()
        for anahtar in anahtarlar:
            if anahtar.lower() in icerik_lower:
                icerik_eslesmeler.append(m)
                break

    if not icerik_eslesmeler:
        return None, 0.0, "yok"

    if len(icerik_eslesmeler) == 1:
        return icerik_eslesmeler[0], 0.80, "içerik"

    sorgu_vektor = model.encode(f"query: {sistem_maddesi}", convert_to_tensor=True)
    en_iyi_skor, en_iyi_madde = 0, None
    for m in icerik_eslesmeler:
        vektor = model.encode(f"query: {m['baslik']} — {m['icerik'][:150]}", convert_to_tensor=True)
        skor = util.cos_sim(sorgu_vektor, vektor).item()
        if skor > en_iyi_skor:
            en_iyi_skor, en_iyi_madde = skor, m
    return en_iyi_madde, round(en_iyi_skor, 3), "içerik"


def excel_olustur(sonuclar):
    satirlar = []
    for s in sonuclar:
        satirlar.append({
            'Sistem Maddesi': s['sistem_maddesi'],
            'Word Başlığı':   s['eslesen_madde']['baslik'] if s['eslesen_madde'] else '—',
            'Word İçeriği':   s['eslesen_madde']['icerik'] if s['eslesen_madde'] else '—',
            'Skor':           s['skor'],
            'Kaynak':         s['kaynak'],
            'Durum':          'Bulundu' if s['eslesen_madde'] else 'Bulunamadı',
        })
    df = pd.DataFrame(satirlar)
    buf = BytesIO()
    df.to_excel(buf, index=False)
    return buf.getvalue()

# ── Arayüz ───────────────────────────────────────────────────────────────────
dosya = st.file_uploader(
    "TİS Word dosyasını yükleyin (.docx)",
    type=["docx"],
    help="Madde başlıkları 'Madde-1', 'MADDE 1' gibi formatlarda olmalıdır"
)

if dosya:
    st.divider()

    with st.spinner(f"📋 {dosya.name} işleniyor..."):
        tis_maddeleri = tis_maddelerini_oku(dosya)

    st.success(f"Word dosyasında **{len(tis_maddeleri)} madde** bulundu")

    sonuclar = []
    progress = st.progress(0, text="Eşleştirme yapılıyor...")

    for i, sistem_maddesi in enumerate(SISTEM_MADDELERI_TANIM.keys()):
        eslesen, skor, kaynak = en_iyi_eslestir(sistem_maddesi, tis_maddeleri)
        sonuclar.append({
            'sistem_maddesi': sistem_maddesi,
            'eslesen_madde':  eslesen,
            'skor':           skor,
            'kaynak':         kaynak,
        })
        progress.progress(
            (i + 1) / len(SISTEM_MADDELERI_TANIM),
            text=f"Eşleştiriliyor: {sistem_maddesi}"
        )

    progress.empty()

    # Özet metrikler
    bulunan    = sum(1 for s in sonuclar if s['eslesen_madde'])
    baslikta   = sum(1 for s in sonuclar if s['kaynak'] == 'başlık')
    icerikte   = sum(1 for s in sonuclar if s['kaynak'] == 'içerik')
    bulunamayan = len(sonuclar) - bulunan

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Toplam Sistem Maddesi", len(sonuclar))
    col2.metric("✅ Bulundu", bulunan)
    col3.metric("🟡 Sadece İçerikte", icerikte)
    col4.metric("❌ Bulunamadı", bulunamayan)

    st.divider()

    # Filtre
    filtre = st.radio(
        "Göster:",
        ["Tümü", "Sadece Bulunanlar", "Sadece Bulunamayanlar"],
        horizontal=True
    )

    # Tablo
    for s in sonuclar:
        if filtre == "Sadece Bulunanlar" and not s['eslesen_madde']:
            continue
        if filtre == "Sadece Bulunamayanlar" and s['eslesen_madde']:
            continue

        if s['eslesen_madde']:
            kaynak_ikon = "🔵" if s['kaynak'] == "başlık" else "🟡"
            with st.expander(
                f"{kaynak_ikon} **{s['sistem_maddesi']}** → {s['eslesen_madde']['baslik']}  `{s['skor']}`"
            ):
                st.markdown(f"**Word Başlığı:** {s['eslesen_madde']['baslik']}")
                st.markdown(f"**Eşleşme Kaynağı:** {s['kaynak'].capitalize()}")
                st.markdown("**Madde İçeriği:**")
                st.text(s['eslesen_madde']['icerik'][:500] + "...")
        else:
            st.error(f"❌ **{s['sistem_maddesi']}** — Bu TİS'te bulunamadı")

    st.divider()

    # Excel indir
    excel_data = excel_olustur(sonuclar)
    st.download_button(
        label="📥 Excel Olarak İndir",
        data=excel_data,
        file_name=dosya.name.replace('.docx', '_eslestirme.xlsx'),
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
