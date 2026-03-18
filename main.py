import cv2
import numpy as np
import matplotlib.pyplot as plt

# ============================================
# PIPELINE DE DETECÇÃO E CONTAGEM DE OBJETOS
# ============================================

def main():

    # 1. CARREGAMENTO DA IMAGEM
    # Aqui carregamos a imagem a partir do caminho definido
    caminho = r"C:\Users\labsfiap\CP1\pexels-photo-289740.jpeg"
    imagem = cv2.imread(caminho)

    # Verificação de erro caso a imagem não seja encontrada
    if imagem is None:
        print("Erro ao carregar imagem")
        return

    # 2. CONVERSÃO PARA ESCALA DE CINZA
    # Reduzimos a complexidade da imagem, eliminando cores
    cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)

    # 3. HISTOGRAMA
    # Exibimos o histograma para analisar a distribuição dos pixels
    plt.hist(cinza.ravel(), 256, [0, 256])
    plt.title("Histograma da Imagem")
    plt.xlabel("Intensidade")
    plt.ylabel("Quantidade de Pixels")
    plt.show()

    # 4. SEGMENTAÇÃO (MÉTODO DE OTSU)
    # Otsu calcula automaticamente o melhor limiar para separar objeto e fundo
    _, segmentada = cv2.threshold(
        cinza, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # 5. OPERAÇÃO MORFOLÓGICA
    # Utilizamos MORPH_OPEN para remover pequenos ruídos da imagem
    kernel = np.ones((5, 5), np.uint8)
    morfologica = cv2.morphologyEx(segmentada, cv2.MORPH_OPEN, kernel)

    # 6. DETECÇÃO DE CONTORNOS
    # Aqui encontramos os contornos dos objetos segmentados
    contornos, _ = cv2.findContours(
        morfologica, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # 7. BOUNDING BOXES E CONTAGEM
    contador = 0

    for cnt in contornos:
        # Calculamos a área do contorno
        area = cv2.contourArea(cnt)

        # BONUS: filtramos objetos muito pequenos (ruído)
        if area < 300:
            continue

        # Criamos o retângulo ao redor do objeto
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(imagem, (x, y), (x + w, y + h), (0, 255, 0), 2)

        contador += 1

    # 8. RESULTADO FINAL
    # Exibimos a quantidade total de objetos detectados
    print(f"Quantidade de objetos detectados: {contador}")

    # Mostramos as imagens do pipeline
    cv2.imshow("Imagem Original com Bounding Boxes", imagem)
    cv2.imshow("Imagem Segmentada", segmentada)
    cv2.imshow("Imagem Morfologica", morfologica)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


# Execução do programa
if __name__ == "__main__":
    main()