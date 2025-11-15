import streamlit as st
import speech_recognition as sr
import os

# Path to your ASL alphabet images folder
ASL_IMAGES_PATH = "data/asl_alphabet"

def recognize_speech():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        st.info("Speak something...")
        audio = r.listen(source)
    
    try:
        text = r.recognize_google(audio)
        st.success(f"Recognized: {text}")
        return text.upper()
    except sr.UnknownValueError:
        st.error("Sorry, could not understand audio")
        return None
    except sr.RequestError as e:
        st.error(f"Could not request results; {e}")
        return None

def display_asl_text(text):
    for char in text:
        if char.isalpha():
            img_path = os.path.join(ASL_IMAGES_PATH, f"{char}.jpg")
            if os.path.exists(img_path):
                st.image(img_path, width=100, caption=char)
            else:
                st.warning(f"No image for '{char}'")

def main():
    st.title("Voice to ASL Sign Translation")
    
    if st.button("Start Listening"):
        text = recognize_speech()
        if text:
            st.write("ASL Signs for your speech:")
            display_asl_text(text)

if __name__ == "__main__":
    main()
