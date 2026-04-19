import os
import whisper
import openai
from gtts import gTTS
from dotenv import load_dotenv

# Carrega a API Key do ficheiro .env
load_dotenv()
openai.api_key = os.getenv('OPENAI_API_KEY')

def processar_assistente():
    language = 'pt'
    
    # 1. Carregamento do Modelo Whisper
    print("A carregar modelo Whisper...")
    model = whisper.load_model("small")

    # 2. Transcrição (Assume-se que tens um ficheiro 'input.wav')
    # Nota: Em local, podes usar bibliotecas como 'sounddevice' para gravar
    audio_input = "request_audio.wav"
    
    if not os.path.exists(audio_input):
        print(f"Erro: Ficheiro {audio_input} não encontrado.")
        return

    print("A transcrever áudio...")
    result = model.transcribe(audio_input, fp16=False, language=language)
    user_text = result["text"]
    print(f"Utilizador: {user_text}")

    # 3. Resposta do ChatGPT
    print("A consultar ChatGPT...")
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[{"role": "user", "content": user_text}]
    )
    chat_response = response.choices[0].message.content
    print(f"IA: {chat_response}")

    # 4. Síntese de Voz (gTTS)
    print("A gerar áudio de resposta...")
    tts = gTTS(text=chat_response, lang=language)
    tts.save("response.wav")
    print("Concluído! Resposta guardada em response.wav")

if __name__ == "__main__":
    processar_assistente()
