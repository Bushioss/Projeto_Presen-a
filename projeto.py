

from flask import Flask, request, jsonify
import cv2
import os
from deepface import DeepFace

app = Flask(__name__)

def iniciar_reconhecimento_facial(nome_aluno_esperado, arquivo_foto):
    video_capture = cv2.VideoCapture(0)
    print(f"\n[IA ATIVADA] Monitorando ambiente. Esperado: {nome_aluno_esperado.upper()}.")

    # SOLUÇÃO DEFINITIVA PARA O ERRO DO CARACTERE "ª":
    # O Python abre o arquivo com segurança e injeta os dados na memória do OpenCV
    pasta_projeto = os.path.dirname(os.path.abspath(__file__))
    caminho_xml_local = os.path.join(pasta_projeto, 'haarcascade_frontalface_default.xml')
    
    classificador = cv2.CascadeClassifier()
    try:
        with open(caminho_xml_local, "r", encoding="utf-8") as f:
            xml_data = f.read()
        
        # Criando um arquivo virtual na memória para o OpenCV ler
        fs = cv2.FileStorage(xml_data, cv2.FileStorage_READ | cv2.FileStorage_MEMORY)
        node = fs.getFirstTopLevelNode()
        classificador.read(node)
        print("[SISTEMA] Detector de rostos carregado com sucesso via memória!")
    except Exception as e:
        print(f"[ERRO CRÍTICO] Falha ao carregar o XML pela memória: {e}")
        return

    contador_frames = 0
    status_validacao = "Analisando..."
    cor_quadrado = (255, 255, 0)

    while video_capture.isOpened():
        ret, frame = video_capture.read()
        if not ret:
            break

        contador_frames += 1

        # Executa a verificação pesada da DeepFace a cada 5 frames
        if contador_frames % 5 == 0:
            try:
                resultado = DeepFace.verify(
                    img1_path = frame, 
                    img2_path = arquivo_foto, 
                    model_name = "VGG-Face", 
                    enforce_detection = False
                )
                
                if resultado["verified"]:
                    status_validacao = f"{nome_aluno_esperado.upper()} CONFIRMADO"
                    cor_quadrado = (0, 255, 0)
                else:
                    status_validacao = "ALUNO INCORRETO"
                    cor_quadrado = (0, 0, 255)
            except Exception as e:
                status_validacao = "Procurando rosto..."
                cor_quadrado = (255, 255, 0)

        # Detecção de estruturas de face usando o classificador carregado
        frame_cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rostos = classificador.detectMultiScale(frame_cinza, 1.1, 5)

        # Desenha as marcações na tela
        for (x, y, largura, altura) in rostos:
            cv2.rectangle(frame, (x, y), (x + largura, y + altura), cor_quadrado, 2)
            cv2.rectangle(frame, (x, y - 35), (x + largura, y), cor_quadrado, cv2.FILLED)
            cv2.putText(frame, status_validacao, (x + 6, y - 10), cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow('Controle de Presenca Autenticado', frame)

        # Pressione 'q' na janela da câmera para fechar manualmente
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    video_capture.release()
    cv2.destroyAllWindows()

@app.route('/iniciar-chamada', methods=['POST'])
def iniciar_chamada():
    dados = request.get_json()
    
    if not dados or 'horario' not in dados or 'aluno_id' not in dados:
        return jsonify({"erro": "Dados incompletos! Envie 'horario' e 'aluno_id'."}), 400
    
    aluno_id = dados['aluno_id'].strip().lower()
    foto_aluno = f"{aluno_id}.jpeg"

    if not os.path.exists(foto_aluno):
        foto_aluno = f"{aluno_id}.jpg"
        if not os.path.exists(foto_aluno):
            return jsonify({"erro": f"Aluno '{aluno_id}' nao possui foto cadastrada na pasta!"}), 404

    print(f"\n[API] Solicitada presenca para o aluno: {aluno_id} as {dados['horario']}")
    
    iniciar_reconhecimento_facial(aluno_id, foto_aluno)
    
    return jsonify({"status": "Sucesso", "mensagem": f"Processamento de {aluno_id} finalizado."}), 200

if __name__ == '__main__':
    app.run(debug=True, port=5000)

# ==============================================================================
# COMANDO DE INSTALAÇÃO DAS DEPENDÊNCIAS (Execute no Terminal / Prompt de Comando):
# pip install flask opencv-python tf-keras deepface
# ==============================================================================



'''{
    "horario": "14:30",
    "aluno_id": "arua"
}'''

'''http://127.0.0.1:5000/iniciar-chamada'''