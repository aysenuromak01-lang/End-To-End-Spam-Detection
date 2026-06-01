import streamlit as st
import joblib

# Eğitilen model ve vektörleştiriciyi yükle
try:
    model = joblib.load("spam_classifier_model.pkl")
    cv = joblib.load("spam_vectorizer.pkl")
except:
    st.error("Model dosyaları bulunamadı! Lütfen önce `.pkl` dosyalarını oluşturun.")
    st.stop()

st.title("📩 Akıllı Spam Mesaj Tespit Sistemi")
st.write("Gelen bir SMS veya e-posta metnini girerek güvenli olup olmadığını analiz edin.")

# Kullanıcı metin giriş alanı
user_message = st.text_area(
    "Analiz edilecek İngilizce mesajı buraya yazın:",
    value="Urgent! You have won a 1-week free cruise prize. Text WON to 88312 to claim now!"
)

# Tahmin Butonu
if st.button("Mesajı Analiz Et"):
    if user_message.strip() != "":
        with st.spinner("Metin örüntüleri inceleniyor..."):
            # Kullanıcı girdisini eğitilmiş vektörleştirici ile dönüştürme
            data = cv.transform([user_message]).toarray()
            
            # Model üzerinden tahmin gerçekleştirme
            prediction = model.predict(data)[0]
            
            # Sonucu ekrana basma (spam / ham)
            if prediction == "ham":
                st.success("🎯 **Tahmin: GÜVENLİ MESAJ (Ham)**")
                st.write("Bu mesaj normal, zararsız bir kullanıcı içeriği olarak değerlendirildi.")
            else:
                st.error("⚠️ **Tahmin: SPAM / ZARARLI MESAJ (Spam)**")
                st.write("Dikkat! Bu mesaj reklam, dolandırıcılık veya kimlik avı (phishing) kalıpları içermektedir.")
    else:
        st.warning("Lütfen analiz için geçerli bir mesaj içeriği girin.")
